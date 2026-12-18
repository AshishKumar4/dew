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
hook, each side split as the dimensions of dx it spans are. Consumers reading dx through a call of the
identity (`derivatives.formed_together`'s reverse: a module's input cotangent leaving only with its
parameters' formed) take it so: what the hook makes past that call leaves the launch held as the call holds
dx. A hook the launch cannot lay keeps the program as written.

A side of a collapsed norm's reverse (a hyper-connection's, its cotangent `[..., parts, width]`) made by a
row-local region its hook alone reads (`_forming`: the write's mix transposed, each stream's residual
cotangent the comb's sum of the next streams' cotangents) is formed in the hook instead (`parted.prologue`,
the hook's sides the region's, each by the axes it follows), its value never written: the hook then runs once
a tile of the rows over every part (`_parted_hook`)."""

from __future__ import annotations

import functools
import math
import weakref
from collections.abc import Callable, Hashable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.extend import core as jcore
from jax.sharding import PartitionSpec

from dew.algebra import forms, parted
from dew.algebra.fusion import LOWERED_AS_REWRITTEN, Index, Written, stages_bound
from dew.nn.derivative_kinds import KernelGlue, marked_call_p
from dew.nn.programs import entrywise, shape_of

LIVE = 3
"""The place among a pullback's arguments of its live leaves (`pulled(saved, operands, cotangent, live)`),
a static of its span (the binder's `nondiff_argnums`), which its call's layout reinserts."""


class _Side(NamedTuple):
    """A value a hook reads beside the launch's result: the program's value handed to the launch (`value`),
    the dimension of the result each of its dimensions spans (`spans`: None for a unit dimension spread over
    one of the result's that is not, which the launch is handed it without, a view), and the value the
    program's equations read (`read`: the broadcast's result where `value` is its operand, else `value`)."""

    value: jcore.Var
    spans: tuple[int | None, ...]
    read: jcore.Var
    merged: tuple[int, int] | None = None
    """Where the value read beside the result's rows' view lays them (`_viewed`): the first of its dimensions
    spanning the view's rows and their count, which the launch is handed merged as the result's rows; its
    `spans` the merged value's."""

    @property
    def dims(self) -> tuple[int, ...]:
        """The dimensions of the result the side the launch reads spans, its spread unit ones dropped."""
        return tuple(dim for dim in self.spans if dim is not None)

    def laid(self, value):
        """`value` (this side's) as the launch reads it: its spread unit dimensions dropped."""
        spread = tuple(place for place, dim in enumerate(self.spans) if dim is None)
        return jax.lax.squeeze(value, spread) if spread else value


def written(index: Index, held: set[int], base, *, products: bool = False) -> list[Written]:
    """Each pullback span of `index`'s body stating its call with a hook (`KernelGlue.hooked`), none of its
    equations `held`, its first result's consumers in its hook (`_hooked`), where the program lowers as
    rewritten (`LOWERED_AS_REWRITTEN`: the hook's call states no derivative of its own) and the launch lays
    the hook (`fusion._held_trace`, a `KernelRefused` keeping the program as written); with `products`, only
    those whose hook forms a side from a product (`_formed`), which the pass takes before XLA's products
    (`xla_dots.written`, whose dot written to the side's dtype would leave the hook its result to read)."""
    from dew.algebra import fusion
    from dew.nn.kernels.selection import KernelRefused

    if not LOWERED_AS_REWRITTEN.get():
        return []
    found = []
    for place in range(len(index.jaxpr.eqns)):
        # Its sides formed in its hook where its launch lays that; else read as the program makes them.
        for forming in (True,) if products else (True, False):
            if place in held or (region := _hooked(index, place, held, forming=forming)) is None or (
                    products and not any(index.jaxpr.eqns[at].primitive in fusion.PRODUCTS
                                         for at in region.places)):
                continue
            try:
                fusion._held_trace(region, base)
            except KernelRefused:
                continue
            held.update(region.places)
            found.append(region)
    return found


def anchored(jaxpr: jcore.Jaxpr) -> bool:
    """Whether `jaxpr`'s body runs a pullback stating its call with a hook (`_reached`) where the program
    lowers as rewritten: a body the pass weighs though it binds no product (`fusion.fused_program`)."""
    return LOWERED_AS_REWRITTEN.get() and any(_reached(equation) is not None for equation in jaxpr.eqns)


class _Reached(NamedTuple):
    """A pullback stating its call with a hook as an equation of a body runs it (`_reached`): the equation's
    result that is its first, its other results in their order (`rest`), the values the equation reads
    (`inputs`), its call with a hook (`call(chain, first, sides, outputs, formed, *inputs, *side values,
    *formed sides' values)`: the hook's outputs, then `rest`'s; `formed` the plan of the sides its hook
    forms, `_Parted`, None for none), and what keys that call beside the region's structure (`identity`);
    `viewed` where the call returns its rank-2 result through its rows' view (`_row_view`: a projection's
    rows flattened in a manual mesh's map and laid back in it), its consumers that view's."""

    first: jcore.Var
    rest: tuple[jcore.Var, ...]
    inputs: tuple[jcore.Var, ...]
    call: Callable
    identity: Hashable
    viewed: bool = False


def _reached(equation: jcore.JaxprEqn) -> _Reached | None:
    """`equation` as a pullback stating its call with a hook (`_Reached`): its span (`_spanned_pullback`), or
    a call whose body runs one (`_held_pullback`): a manual mesh's map running it on each device's rows (a
    norm's reverse, `sharding.on_shards`), its rule's glue around it; None otherwise."""
    from jax._src import shard_map

    from dew.algebra import fusion

    if equation.primitive is shard_map.shard_map_p:
        return _held_pullback(equation, equation.params["jaxpr"])
    if equation.primitive not in fusion._RULED:
        return None
    found = _spanned_pullback(equation)
    kind = equation.params.get("kind")
    if found is not None or (equation.primitive is marked_call_p and not isinstance(kind, KernelGlue)):
        return found
    body = fusion.called(equation)
    return None if body is None else _held_pullback(equation, body)


def _spanned_pullback(equation: jcore.JaxprEqn) -> _Reached | None:
    """`equation` as a pullback span stating its call with a hook: the span itself, or reached through its
    rule's own calls (`fusion._declared_launch`), over the operands it was declared over or those of them it
    still reads (`KernelGlue.read`), its first result among the equation's, and the equation's operands its
    pruned span no longer reads (a rule's call around it hands it them) after them, which its call reads
    none of; None otherwise."""
    from dew.algebra import fusion

    found = fusion._declared_launch(equation)
    if found is None:
        return None
    span, operands, places = found
    kind = span.params["kind"]
    if not isinstance(kind, KernelGlue) or kind.hooked is None or kind.layout is None:
        return None
    variables = tuple(var for var in operands if isinstance(var, jcore.Var))
    given = kind.given([forms.aval(var) for var in variables])
    if len(variables) != len(operands) or given is None:
        return None
    statics = dict(kind.statics)
    if LIVE not in statics:
        raise ValueError("a hooked pullback's live leaves are its span's static argument (nondiff_argnums "
                         f"({LIVE},)), which its call's layout reinserts; its span holds them as an operand")
    # The hook is on the first operand's cotangent (`Realization.hooked`), the pullback's first result only
    # where that operand is live: its results are its live operands' cotangents in order (a norm's
    # reverse for its weight alone returns the weight's gradient first).
    live = statics[LIVE]
    if live is not None and not (isinstance(live, tuple) and live[:1] == (0,)):
        return None
    kept = tuple(range(len(span.outvars))) if kind.kept is None else kind.kept
    placed = [(var, kept[place]) for var, place in zip(equation.outvars, places, strict=True)]
    first = [var for var, place in placed if place == 0]
    if len(first) != 1:
        return None
    rest = tuple((var, place) for var, place in placed if place != 0)
    handed = set(variables)
    unread = tuple(dict.fromkeys(var for var in equation.invars
                                 if isinstance(var, jcore.Var) and var not in handed))
    call = functools.partial(_call, kind, tuple(place for _, place in rest), given, len(unread))
    return _Reached(first[0], tuple(var for var, _ in rest), (*variables, *unread), call,
                    ("spanned", kind.hooked, given))


_FOUND: weakref.WeakKeyDictionary[jcore.Jaxpr, tuple[tuple[int, _Reached], ...]] = weakref.WeakKeyDictionary()
"""Each call's body's hooked pullbacks (`_reached`) by place, found once a body: the pass asks of every call
it visits at every depth (`anchored`)."""


def _held_pullback(equation: jcore.JaxprEqn, body: jcore.Jaxpr) -> _Reached | None:
    """A call (`equation`, of `body`) whose body runs one pullback stating its call with a hook (`_reached`,
    at any depth of such calls), its first result one of the body's results and read by nothing else of it:
    the call's, its first the call's result of it and its call the body's own with the pullback's hook
    (`_held_call`), a manual mesh's map's on each device's rows, each side split as the result's
    dimensions it spans are; None otherwise (a protected span's body, a checkpoint's: never reached)."""
    found = _FOUND.get(body)
    if found is None:
        # A pullback whose results nothing of the body reads is none it runs (a transpose leaves its rule's
        # dead primal beside the pullback it reads).
        read = {var for each in (*(inner.invars for inner in body.eqns), body.outvars) for var in each
                if isinstance(var, jcore.Var)}
        found = _FOUND.setdefault(body, tuple(
            (place, reached) for place, inner in enumerate(body.eqns)
            if any(var in read for var in inner.outvars) and (reached := _reached(inner)) is not None))
    inputs = tuple(var for var in equation.invars if isinstance(var, jcore.Var))
    if len(found) != 1 or body.constvars or len(inputs) != len(equation.invars):
        return None
    ((place, inner),) = found
    passed = _passed(equation, body, inner.first)
    if passed is None:
        return None
    path, last = passed
    out = [index for index, var in enumerate(body.outvars) if var is last]
    if len(out) != 1 or any(last in each.invars for each in body.eqns):
        return None
    viewed = any(step.primitive is jax.lax.reshape_p for step in path)
    if viewed and _rows_split(equation, out[0], len(shape_of(last))) is None:
        return None
    rest = tuple(var for index, var in enumerate(equation.outvars) if index != out[0])
    call = functools.partial(_held_call, equation, body, place, inner, path, out[0])
    return _Reached(equation.outvars[out[0]], rest, inputs, call, ("held", inner.identity, out[0]), viewed)


def _passed(equation: jcore.JaxprEqn, body: jcore.Jaxpr, first: jcore.Var
            ) -> tuple[tuple[jcore.JaxprEqn, ...], jcore.Var] | None:
    """The equations of `body` (`equation`'s) carrying the pullback's `first` result on unchanged to the
    value they end in, each its one reader: a sum over a manual mesh's axes that hold one device each (a
    replicated operand's cotangent summed over the map's unsplit axes, `pvary`'s transpose), or once its
    rows' view (`_row_view`: a projection's rows flattened in the map laid back), the value itself; None
    where another reads it."""
    from jax._src import shard_map
    from jax._src.lax import parallel

    mesh = equation.params["mesh"] if equation.primitive is shard_map.shard_map_p else None
    sums = (jax.lax.psum_p, parallel.psum_invariant_p)
    path, current, viewed = [], first, False
    while (readers := [each for each in body.eqns if current in each.invars]):
        reader = readers[0]
        if len(readers) != 1:
            return None
        if not viewed and reader.primitive is jax.lax.reshape_p:
            if _row_view(reader, shape_of(current), {current}) is None:
                return None
            viewed = True
        elif mesh is None or reader.primitive not in sums or len(reader.invars) != 1 or not all(
                isinstance(axis, str) and mesh.shape[axis] == 1 for axis in reader.params["axes"]):
            return None
        path.append(reader)
        current = reader.outvars[0]
    return tuple(path), current


def _rows_split(equation: jcore.JaxprEqn, out: int, rank: int) -> PartitionSpec | None:
    """How a manual mesh's map (`equation`) splits its result `out`'s rows' view laid as the launch's rows
    (`[rows, columns]`, `_viewed`): its first row dimension's split as the rows', its columns' as theirs;
    the empty split for a call of no map; None where it splits a later row dimension (a device's rows then
    no one block of the launch's)."""
    from jax._src import shard_map

    if equation.primitive is not shard_map.shard_map_p:
        return PartitionSpec()
    spec = equation.params["out_specs"][out]
    entries = (*spec, *(None,) * (rank - len(spec)))
    if any(entries[1:-1]):
        return None
    return PartitionSpec(entries[0], entries[-1])


def _hooked(index: Index, place: int, held: set[int], *, forming: bool) -> Written | None:
    """The region of the pullback at `place` (`_reached`) and its first result's consumers (`written`):
    each equation after it, entrywise, of that result's shape or of its rows' one view (`_row_view`, the
    reshape laying it so among them), reading it or a value the region made and otherwise a literal, a
    value of its shape or a broadcast of a lower one (`_Side`), as many of them in order as the region can
    be written before any reader of what it makes outside it (`_region`: a later consumer's side made from
    the pullback's other results waits for them); with `forming`, only where a side of them its hook forms
    (`_formed`); None where none is."""
    jaxpr = index.jaxpr
    pullback = _reached(jaxpr.eqns[place])
    if pullback is None:
        return None
    first = pullback.first
    shape, view = shape_of(first), None
    if pullback.viewed:
        # The call laid its rank-2 result as its rows' view itself: the consumers its view's.
        view, shape = shape, (math.prod(shape[:-1]), shape[-1])
    # The pullback's other results, which its launch makes only as it stores the hook's: none a side of it,
    # nor a result of the call of the identity the consumers read dx through returning another operand.
    others = set(pullback.rest)
    made, chain, tie = {first}, [], None
    for at in range(place + 1, len(jaxpr.eqns)):
        equation = jaxpr.eqns[at]
        if at in held or not any(isinstance(var, jcore.Var) and var in made for var in equation.invars):
            continue
        if equation.primitive is jax.lax.reshape_p:
            laid_out = _row_view(equation, shape, made)
            if laid_out is not None and view in (None, laid_out):
                view = laid_out
                chain.append((at, ()))
                made.update(equation.outvars)
            continue
        if (tied := _tied(equation)) is not None:
            passed = set(_passed_through(tied, made))
            if tie is None and passed:
                tie = tied
                chain.append((at, ()))
                made.update(passed)
                others.update(var for var in equation.outvars if var not in passed)
            continue
        out = shape_of(equation.outvars[0]) if equation.outvars else None
        if out is None or out not in (shape, view):
            continue
        read = [None if var in others else _side(index, var, out, shape) for var in equation.invars
                if isinstance(var, jcore.Var) and var not in made]
        laid = [side for side in read if side is not None]
        if (not entrywise(equation.primitive) or equation.effects or len(laid) != len(read)
                or any(shape_of(var) != out for var in equation.outvars)):
            continue
        chain.append((at, tuple(laid)))
        made.update(equation.outvars)
    for count in range(len(chain), 0, -1):
        formed = _formed(index, place, pullback, chain[:count], held) if forming else None
        if forming and formed is None:
            continue
        if (region := _region(index, place, pullback, chain[:count], formed)) is not None:
            return region
    return None


def _region(index: Index, place: int, pullback: _Reached, chain: Sequence[tuple[int, tuple[_Side, ...]]],
            formed: _Parted | None) -> Written | None:
    """The pullback at `place` with the consumers `chain` (each its place and its sides) in its hook, and
    the regions forming the sides `formed` plans (`_Parted`) in it too, written where its every input is
    made and before any reader of what it makes outside it; None where no such place is."""
    jaxpr, first = index.jaxpr, pullback.first
    forming = () if formed is None else formed.formed
    places = tuple(sorted({place, *(at for at, _ in chain), *(at for each in forming for at in each.places)}))
    outputs = tuple(var for var in (first, *(out for at, _ in chain for out in jaxpr.eqns[at].outvars))
                    if var in index.escaping or not index.readers.get(var, set()) <= set(places))
    readers = [reader for var in (*outputs, *pullback.rest) for reader in index.readers.get(var, ())
               if reader not in places]
    sided = (tuple({side.read: side for _, laid in chain for side in laid}.values()) if formed is None
             else tuple(side for side, _ in formed.named))
    leaves = tuple(var for each in forming for var in each.sides)
    # The rows' view laid by no equation of the hook, which reads each value of it as its rows' tile; the
    # program's reshape laying it (`_row_view`) lays each output of the view the launch stores as its rows.
    # A call of the identity (`_tied`) none either: each of its results of a value the region makes that
    # value, those it fences and what is made of them past it (`fenced`); its others its other operands
    # (`tied`), past the launch.
    made = {first, *(out for at, _ in chain for out in jaxpr.eqns[at].outvars)}
    viewed: dict[jcore.Var, jcore.Var] = {}
    hooked, laying, tie, fenced = [], None, None, set()
    for at, _ in chain:
        equation = jaxpr.eqns[at]
        invars = [viewed.get(var, var) if isinstance(var, jcore.Var) else var for var in equation.invars]
        if any(isinstance(var, jcore.Var) and var in fenced for var in equation.invars):
            fenced.update(equation.outvars)
        if equation.primitive is jax.lax.reshape_p and isinstance(invars[0], jcore.Var):
            viewed[equation.outvars[0]], laying = invars[0], equation
        elif (found := _tied(equation)) is not None:
            tie = found
            passed = _passed_through(found, made)
            viewed.update((var, operand) for var, source in passed.items()
                          if isinstance(operand := invars[source], jcore.Var))
            fenced.update(var for var in passed if found.fenced_at(var))
        else:
            hooked.append(equation.replace(invars=invars))
    if not hooked:
        # Only a view or a call of the identity after it: no consumer for the hook to take, and a map's body
        # so written would hide its pullback from the walk past the map (`_held_pullback`).
        return None
    tied = () if tie is None else tuple(var for var in outputs if var in tie.equation.outvars
                                        and var not in viewed)
    kept = tuple(var for var in outputs if var not in tied)
    # The barrier's every operand the region makes none of, read or not, as the call fences them all.
    fence = () if tie is None else tuple(
        operand for place in tie.held
        if not (isinstance(operand := tie.equation.invars[place], jcore.Var) and operand in made))
    operands = () if tie is None else tuple(tie.operand(var) for var in tied)
    extra = tuple(dict.fromkeys(var for var in (*fence, *operands)
                                if isinstance(var, jcore.Var) and var not in pullback.rest))
    inputs = (*pullback.inputs, *(side.value for side in sided), *leaves, *extra)
    at = max([place, *(index.producer[var] + 1 for var in inputs if var in index.producer)])
    if not outputs or any(reader < at for reader in readers):
        return None
    stored = tuple(viewed.get(var, var) for var in kept)
    laid = tuple(None if laying is None or shape_of(var) == shape_of(first) else laying for var in kept)
    call = functools.partial(_viewed, functools.partial(pullback.call, tuple(hooked), first, sided, stored,
                                                        formed),
                             len(pullback.inputs), tuple(side.merged for side in sided), laid)
    if tie is not None:
        call = functools.partial(
            _formed_after, call, pullback.rest, extra, len(kept),
            tuple(place for place, var in enumerate(kept) if var in fenced), fence,
            tuple((tie.operand(var), tie.fenced_at(var)) for var in tied))
    # Its identity: the region over the values its equations read (a side's as the program reads it, its
    # broadcast's result), each side's array, the dimensions of the result it spans and the rows it merges,
    # and its pullback's.
    bounded = (*pullback.inputs, *(side.read for side in sided), *leaves, *extra)
    # Each formed side by its place among the region's (`structure`'s order), so alike layers share a trace.
    key = ("hooked", pullback.identity,
           tuple((forms.aval(side.value), side.spans, side.merged) for side in sided),
           tuple((places.index(index.producer[each.read]), each.rows) for each in forming),
           index.structure(bounded, places, (*kept, *tied, *pullback.rest)))
    return Written(places, inputs, (*kept, *tied, *pullback.rest), at, call, key)

class _Tie(NamedTuple):
    """A call of the identity a hooked result's consumers read it through (`_tied`): the equation, each
    result's operand place (`places`) and whether it leaves through the call's barrier (`fenced`, by the
    result's position: a result forwarding its operand as it is beside a fenced one of the same is not), and
    the places of every operand the barrier fences, in its order (`held`: an input's cotangent leaving only
    with its parameters' formed, `derivatives.formed_together`'s reverse), none where it fences none."""

    equation: jcore.JaxprEqn
    places: tuple[int, ...]
    fenced: tuple[bool, ...]
    held: tuple[int, ...]

    def operand(self, var: jcore.Var):
        """The operand the call returns as its result `var`."""
        return self.equation.invars[self.places[self.equation.outvars.index(var)]]

    def fenced_at(self, var: jcore.Var) -> bool:
        """Whether the call's result `var` leaves through its barrier."""
        return self.fenced[self.equation.outvars.index(var)]


def _tied(equation: jcore.JaxprEqn) -> _Tie | None:
    """`equation` as a call of the identity (`_Tie`): a marked span whose body returns each result an operand
    as it is or through one `jax.lax.optimization_barrier` over its operands (`derivatives.formed_together`'s
    reverse, its kind's statement dropped, `derivative_kinds.undeclared`); None for any other."""
    from dew.algebra import fusion

    body = fusion.called(equation) if equation.primitive is marked_call_p else None
    if body is None or body.constvars or len(body.eqns) > 1 or len(body.invars) != len(equation.invars):
        return None
    operands = {var: place for place, var in enumerate(body.invars)}
    barrier = body.eqns[0] if body.eqns else None
    if barrier is not None and (barrier.primitive is not jax.lax.optimization_barrier_p or not all(
            isinstance(var, jcore.Var) and var in operands for var in barrier.invars)):
        return None
    pairs = () if barrier is None else zip(barrier.outvars, barrier.invars, strict=True)
    through = {out: operand for out, operand in pairs if isinstance(operand, jcore.Var)}
    places = [operands.get(through.get(var, var)) if isinstance(var, jcore.Var) else None
              for var in body.outvars]
    if any(place is None for place in places):
        return None
    held = () if barrier is None else tuple(operands[var] for var in barrier.invars
                                            if isinstance(var, jcore.Var))
    return _Tie(equation, tuple(place for place in places if place is not None),
                tuple(var in through for var in body.outvars), held)


def _passed_through(tie: _Tie, made: set) -> dict[jcore.Var, int]:
    """Each result of the call of the identity (`tie`) returning a value the region makes (`made`), with
    that operand's place."""
    return {var: place for var, place in zip(tie.equation.outvars, tie.places, strict=True)
            if isinstance(tie.equation.invars[place], jcore.Var) and tie.equation.invars[place] in made}


def _formed_after(call: Callable, rest: Sequence[jcore.Var], extra: Sequence[jcore.Var], kept: int,
                  held: Sequence[int], fence: Sequence, tied: Sequence[tuple], *values):
    """`call` (a region's, `_viewed`) over `values`, the `extra` operands of the call of the identity its
    consumers read the result through (`_tied`) last and none of its: its `kept` stored results, those at
    `held` (made of what the call fenced) leaving through one barrier with every other operand it fenced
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


def _row_view(equation: jcore.JaxprEqn, shape: tuple[int, ...], made: set) -> tuple[int, ...] | None:
    """The shape a reshape (`equation`) lays a value of the region (`made`) of a rank-2 result's `shape`
    (`[rows, columns]`) in where it views its rows alone: their count split into the leading dimensions, the
    columns kept (a flattened product's `[batch * sequence, hidden]` read back as `[batch, sequence,
    hidden]`); None for any other reshape."""
    laid = shape_of(equation.outvars[0])
    operand = equation.invars[0]
    if (len(shape) != 2 or len(equation.invars) != 1 or equation.params.get("dimensions") is not None
            or not isinstance(operand, jcore.Var) or operand not in made or shape_of(operand) != shape):
        return None
    if len(laid) < 2 or laid == shape or laid[-1] != shape[-1] or math.prod(laid[:-1]) != shape[0]:
        return None
    return laid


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


class _Forming(NamedTuple):
    """A side of a hook its launch forms in the hook (`_formed`): the value it forms (`read`), its region's
    equations' places in order, the values the region reads from elsewhere (`sides`, in their first reads'
    order) and the axes each follows by name (`axes`, `parted.ROLES`'), the count of the side's
    (`[*rows, parts, columns]`) leading dimensions its rows are, and the program making its tiles a part
    each from its sides' reads (`parted.prologue`)."""

    read: jcore.Var
    places: tuple[int, ...]
    sides: tuple[jcore.Var, ...]
    axes: tuple[tuple[str, ...], ...]
    rows: int
    program: Callable


class _Parted(NamedTuple):
    """A hook with sides formed in it (`_formed`): the regions forming them (`formed`) and each other side
    of the hook beside the axes it follows by name (`named`, `_named`'s), in the order the hook reads them."""

    formed: tuple[_Forming, ...]
    named: tuple[tuple[_Side, tuple[str, ...]], ...]


def _formed(index: Index, place: int, pullback: _Reached, chain: Sequence[tuple[int, tuple[_Side, ...]]],
            held: set[int]) -> _Parted | None:
    """The sides of `chain`'s hook on the pullback at `place` its launch forms in it: each of the cotangent's
    whole shape (`[*rows, parts, columns]`, parts and columns apart) made by a region of equations `parted`
    binds (`parted.unrolls`) whose values the chain alone reads, the region's own sides each led by the rows
    and holding a row's parts, a pair of them, its columns or nothing (`parted.ROLES`), and each other side
    of the chain following such axes too (`_named`), their plan (`_Parted`); None where any of that fails."""
    shape = shape_of(pullback.first)
    if len(shape) < 3 or shape[-2] in (1, shape[-1]):
        return None
    rows, (parts, columns) = len(shape) - 2, shape[-2:]
    readers = {at for at, _ in chain}
    sides = {side.read: side for _, laid in chain for side in laid}
    pulled = {pullback.first, *pullback.rest}
    found = tuple(forming for side in sides.values()
                  if side.value is side.read and shape_of(side.read) == shape
                  and (forming := _forming(index, side.read, readers, rows, parts, columns, held, pulled)))
    made, named = {forming.read for forming in found}, []
    for side in sides.values():
        if side.read not in made:
            if (axes := _named(side, rows)) is None:
                return None
            named.append((side, axes))
    return _Parted(found, tuple(named)) if found else None


def _forming(index: Index, read: jcore.Var, readers: set[int], rows: int, parts: int, columns: int,
             held: set[int], pulled: set[jcore.Var]) -> _Forming | None:
    """The region making `read` that its hook may form (`_Forming`): `read` made by an equation `parted`
    binds, read by `readers` alone, and every equation before it of such making a value the region alone
    reads (one `readers` read too is a side of the hook, which the program then makes as written: a residual
    the chain reads both as it is and rounded); the values it reads from elsewhere its sides, each led by
    `read`'s rows and holding past them a row's parts, a pair of them, its columns or nothing
    (`parted.ROLES`), none of the pullback's results (`pulled`); None where no such region is."""
    jaxpr, shape = index.jaxpr, shape_of(read)
    if read in index.escaping or not index.readers.get(read, set()) <= readers or read not in index.producer:
        return None

    def bound(at: int) -> bool:
        equation = jaxpr.eqns[at]
        return (at not in held and len(equation.outvars) == 1
                and parted.unrolls([equation], rows, parts, columns))

    # Every equation `parted` binds before the side's, then those making a value read outside them.
    region, pending = set(), [index.producer[read]]
    while pending:
        at = pending.pop()
        if at in region or not bound(at):
            continue
        region.add(at)
        pending += [index.producer[var] for var in jaxpr.eqns[at].invars
                    if isinstance(var, jcore.Var) and var in index.producer]
    while read_out := {at for at in region for var in jaxpr.eqns[at].outvars
                       if var in index.escaping
                       or not index.readers.get(var, set()) <= (region | readers if var is read else region)}:
        region -= read_out
    if index.producer[read] not in region:
        return None
    places = tuple(sorted(region))
    made = {var for at in places for var in jaxpr.eqns[at].outvars}
    sides = tuple(dict.fromkeys(var for at in places for var in jaxpr.eqns[at].invars
                                if isinstance(var, jcore.Var) and var not in made))
    axes = []
    for var in sides:
        roles = parted.roles(shape_of(var), rows, parts, columns)
        named = None if roles is None else parted.ROLES.get(tuple(role for role in roles if role is not None))
        if var in pulled or shape_of(var)[:rows] != shape[:rows] or named is None:
            return None
        axes.append(named)
    return _Forming(read, places, sides, tuple(axes), rows,
                    parted.prologue([jaxpr.eqns[at] for at in places], sides, read, rows, parts, columns))


def _named(side: _Side, rows: int) -> tuple[str, ...] | None:
    """The axes a side of a collapsed cotangent's hook follows by name (`parted.ROLES`'): the rows' every
    dimension, then the parts', the columns' or both; None where it spans another set (not every row)."""
    held = {tuple(range(rows)): (), (*range(rows), rows): (parted.PARTS,),
            (*range(rows), rows + 1): (parted.COLUMNS,), (*range(rows), rows, rows + 1): (parted.PARTS,
                                                                                         parted.COLUMNS)}
    roles = held.get(side.dims)
    return None if roles is None else parted.ROLES[roles]


def _side(index: Index, var: jcore.Var, shape: tuple[int, ...], own: tuple[int, ...]) -> _Side | None:
    """`var`, a value a consumer of a pullback's result reads beside it, as a side of the hook (`_Side`):
    a broadcast's operand by the dimensions of the result it spans, any other value by its own dimensions,
    either one's unit dimensions a consumer spreads over the result's dropped as the launch reads it (a
    gate's `[t, h, 1]`, however laid out, read as `[t, h]`); a broadcast of a scalar, which no launch lays as
    a side, by its result. Beside the result's rows' view (`shape`, not the result's `own`), the dimensions
    of the view's rows it spans merged as the result's rows (`_Side.merged`). None where `var` spreads over
    `shape` by no unit dimensions alone, or spans some of a view's rows and not the others."""
    held = shape_of(var)
    if len(held) != len(shape) or any(size not in {1, whole}
                                      for size, whole in zip(held, shape, strict=True)):
        return None
    equation = _made_by(index, var, jax.lax.broadcast_in_dim_p)
    if equation is None or not isinstance(operand := equation.invars[0], jcore.Var) or not shape_of(operand):
        value, dims = var, tuple(range(len(shape)))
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
        return _Side(value, based, var)
    start = spanning[0]
    if (spanning != list(range(start, start + rows))
            or [spans[place] for place in spanning] != list(range(rows))):
        return None
    return _Side(value, (*based[:start], 0, *based[start + rows:]), var, (start, rows))


def _made_by(index: Index, var: jcore.Var, primitive) -> jcore.JaxprEqn | None:
    """The equation of `primitive` making `var` in `index`'s body, None where another makes it or none."""
    place = index.producer.get(var)
    equation = None if place is None else index.jaxpr.eqns[place]
    return equation if equation is not None and equation.primitive is primitive else None


def _call(kind: KernelGlue, kept: Sequence[int], given: Sequence[int], unread: int,
          chain: Sequence[jcore.JaxprEqn], first: jcore.Var, sides: Sequence[_Side],
          outputs: Sequence[jcore.Var], formed: _Parted | None, *values):
    """The span's pullback with its hook (`KernelGlue.hooked`): the hook the chain's equations bound over a
    tile of the result rounded to its own dtype as the program stores it, and of each side spread over it
    (`fusion.stages_bound`), its outputs `outputs` in their dtypes; then the span's other kept results. Over
    the arrays its span was bound over, each it no longer reads (`given`, `KernelGlue.read`) a zero of its
    type: its body never read it, its hooked call takes its type alone (a reverse typed as its operand); the
    `unread` operands its equation handed it after them, none read. With sides `formed` in the hook, the
    hook over every part a tile (`_parted_hook`), their regions' sides the last of `values`."""
    from jax._src import ad_util

    from dew.nn.kernels.templates.hooks import Hook, Side

    def hook(tile, *tiles):
        bound = stages_bound(chain, {first: tile.astype(forms.aval(first).dtype),
                                     **{side.read: each for side, each in zip(sides, tiles, strict=True)}},
                             tile.shape)
        return tuple(bound[var] for var in outputs)

    stored = tuple(str(forms.aval(var).dtype) for var in outputs)
    read = dict(zip(given, values[:len(given)], strict=True))
    arrays = [read[place] if place in read else ad_util.zeros_like_aval(aval)
              for place, aval in enumerate(kind.operands)]
    start = len(given) + unread
    plain, leaves = values[start:start + len(sides)], values[start + len(sides):]
    laid = (_parted_hook(chain, first, outputs, formed, plain, leaves) if formed is not None else Hook(
        hook, tuple(Side(side.laid(value), side.dims) for value, side in zip(plain, sides, strict=True))))
    hooked, layout = kind.hooked, kind.layout
    if hooked is None or layout is None:
        raise ValueError("a hooked region's span states its call with a hook and its layout "
                         "(`_spanned_pullback`)")
    fused, rest = layout(functools.partial(hooked, hook=laid, stored_as=stored), *arrays)
    return (*fused, *(rest[place - 1] for place in kept))


def _parted_hook(chain: Sequence[jcore.JaxprEqn], first: jcore.Var, outputs: Sequence[jcore.Var],
                 formed: _Parted, plain: Sequence, leaves: Sequence):
    """The hook of `chain` on a collapsed cotangent (`[*rows, parts, columns]`) with the sides `formed` plans
    formed in it: its other sides each by the axes it follows by name (`plain`'s values), each formed side's
    region's after them (`leaves`); called once a tile of the rows over every part
    (`fn(cotangent_parts, *reads)`), it forms each formed side's parts (`_Forming.program`) and binds the
    chain a part at a time over the cotangent's part and each side's (a value's or a row's columns' the same
    at every part), each output's parts its result."""
    from dew.nn.kernels.templates.hooks import Hook, Side

    rows = formed.formed[0].rows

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
                values[side.read] = jnp.broadcast_to(laid, tile.shape)
            bound = stages_bound(chain, values, tile.shape)
            for at, var in enumerate(outputs):
                made[at].append(bound[var])
        return tuple(tuple(each) for each in made)

    laid = [Side(side.laid(value), axes) for (side, axes), value in zip(formed.named, plain, strict=True)]
    held = ((var, axes) for each in formed.formed for var, axes in zip(each.sides, each.axes, strict=True))
    for (var, axes), value in zip(held, leaves, strict=True):
        kept = tuple(extent for extent in shape_of(var)[rows:] if extent != 1)
        # Its rows as handed: a map's device's own.
        laid.append(Side(value.reshape((*jnp.shape(value)[:rows], *kept)), axes))
    return Hook(fn, tuple(laid))


def _held_call(equation: jcore.JaxprEqn, body: jcore.Jaxpr, place: int, inner: _Reached,
               path: Sequence[jcore.JaxprEqn], out: int, chain: Sequence[jcore.JaxprEqn], first: jcore.Var,
               sides: Sequence[_Side], outputs: Sequence[jcore.Var], formed: _Parted | None, *values):
    """A call (`equation`, of `body`) with the pullback at `place` of its body (`inner`) called with its
    hook (`_Reached.call`): the body as written, the pullback's first result (the call's at `out`, through
    `path`'s sums over unit axes, `_passed`) never made, its hook's outputs the call's first, each through
    `path` as that result went; then the call's other results. A manual mesh's map runs it on
    each device's rows, its hook's outputs split as that result is and each side as the result's dimensions
    it spans are; any other call's body runs where the call stood (no derivative is taken past it,
    `LOWERED_AS_REWRITTEN`)."""
    from jax._src import shard_map

    count = len(body.invars)

    def local(*arrays):
        values = dict(zip(body.invars, arrays[:count], strict=True))
        stages_bound(body.eqns[:place], values)
        made = inner.call(chain, first, sides, outputs, formed, *(values[var] for var in inner.inputs),
                          *arrays[count:])
        values.update(zip(inner.rest, made[len(outputs):], strict=True))
        stages_bound([each for each in body.eqns[place + 1:] if not any(each is step for step in path)],
                     values)
        kept = (var for index, var in enumerate(body.outvars) if index != out)
        return (*map(passed_on, made[:len(outputs)]),
                *(var.val if isinstance(var, jcore.Literal) else values[var] for var in kept))

    def passed_on(value):
        for step in path:
            value = stages_bound([step], {step.invars[0]: value})[step.outvars[0]]
        return value

    if equation.primitive is not shard_map.shard_map_p:
        return local(*values)
    params = equation.params
    spec = params["out_specs"][out]
    entries = (*spec, *(None,) * (len(shape_of(first)) - len(spec)))
    if any(step.primitive is jax.lax.reshape_p for step in path):
        # Each side merged as the launch's rows (`_viewed`), split as they are (`_rows_split`).
        entries = tuple(_rows_split(equation, out, len(entries)) or ())
    others = tuple(each for index, each in enumerate(params["out_specs"]) if index != out)
    split = tuple(PartitionSpec(*(None if dim is None else entries[dim] for dim in side.spans))
                  for side in sides)
    # A formed side's region's sides split by their rows, as the result's are.
    split += tuple(PartitionSpec(*entries[:forming.rows], *(None,) * (len(shape_of(var)) - forming.rows))
                   for forming in (() if formed is None else formed.formed) for var in forming.sides)
    mapped = jax.shard_map(local, mesh=params["mesh"], check_vma=params["check_vma"],
                           axis_names=set(params["newly_manual_axes"]),
                           in_specs=(*params["in_specs"], *split), out_specs=(spec,) * len(outputs) + others)
    return mapped(*values)
