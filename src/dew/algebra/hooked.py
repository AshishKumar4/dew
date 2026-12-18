"""A launch's pullback whose first result's consumers the algebra pass writes into the launch's own hook
(`dew.nn.derivatives.Realization.hooked`, `KernelGlue.hooked`): where the program lowers as rewritten, a
pullback span stating its call with a hook takes the entrywise equations of its first result's shape after it
(a norm's dx, the streams' cotangent sum and casts after it: the custom-call boundaries' largest row, each a
fusion of its own reading dx back) as that hook, applied before the launch stores its result, each value
they read beside dx a side of it by the dimensions of dx it spans (a broadcast's operand by its dimensions,
any other by its own, the unit dimensions either spreads over dx's dropped as the launch reads it), each
value they make that the program reads stored in its own dtype; the span's other results as its pullback
returns them. A pullback a manual mesh's map runs on each device's rows (a
norm's reverse under fully sharded weights, `sharding.on_shards`) takes them so too, its map's own with the
hook, each side split as the dimensions of dx it spans are. A hook the launch cannot lay keeps the program
as written.

A side of a collapsed norm's reverse (a hyper-connection's, its cotangent `[..., parts, width]`) made by a
row-local region its hook alone reads (`_forming`: the write's mix transposed, each stream's residual
cotangent the comb's sum of the next streams' cotangents) is formed in the hook instead (`parted.prologue`,
the hook's sides the region's, each by the axes it follows), its value never written: the hook then runs once
a tile of the rows over every part (`_parted_hook`)."""

from __future__ import annotations

import functools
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
    forms, `_Parted`, None for none), and what keys that call beside the region's structure (`identity`)."""

    first: jcore.Var
    rest: tuple[jcore.Var, ...]
    inputs: tuple[jcore.Var, ...]
    call: Callable
    identity: Hashable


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
        found = _FOUND.setdefault(body, tuple((place, reached) for place, inner in enumerate(body.eqns)
                                              if (reached := _reached(inner)) is not None))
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
    rest = tuple(var for index, var in enumerate(equation.outvars) if index != out[0])
    call = functools.partial(_held_call, equation, body, place, inner, path, out[0])
    return _Reached(equation.outvars[out[0]], rest, inputs, call, ("held", inner.identity, out[0]))


def _passed(equation: jcore.JaxprEqn, body: jcore.Jaxpr, first: jcore.Var
            ) -> tuple[tuple[jcore.JaxprEqn, ...], jcore.Var] | None:
    """The equations of `body` (`equation`'s) carrying the pullback's `first` result on unchanged to the
    value they end in, each its one reader: a sum over a manual mesh's axes that hold one device each (a
    replicated operand's cotangent summed over the map's unsplit axes, `pvary`'s transpose), the value
    itself; None where another reads it."""
    from jax._src import shard_map
    from jax._src.lax import parallel

    mesh = equation.params["mesh"] if equation.primitive is shard_map.shard_map_p else None
    sums = (jax.lax.psum_p, parallel.psum_invariant_p)
    path, current = [], first
    while (readers := [each for each in body.eqns if current in each.invars]):
        reader = readers[0]
        if mesh is None or len(readers) != 1 or reader.primitive not in sums or len(reader.invars) != 1:
            return None
        if not all(isinstance(axis, str) and mesh.shape[axis] == 1 for axis in reader.params["axes"]):
            return None
        path.append(reader)
        current = reader.outvars[0]
    return tuple(path), current


def _hooked(index: Index, place: int, held: set[int], *, forming: bool) -> Written | None:
    """The region of the pullback at `place` (`_reached`) and its first result's consumers (`written`):
    each equation after it, entrywise, of that result's shape, reading it or a value the region made and
    otherwise a literal, a value of its shape or a broadcast of a lower one (`_Side`), as many of them in
    order as the region can be written before any reader of what it makes outside it (`_region`: a later
    consumer's side made from the pullback's other results waits for them); with `forming`, only where a
    side of them its hook forms (`_formed`); None where none is."""
    jaxpr = index.jaxpr
    pullback = _reached(jaxpr.eqns[place])
    if pullback is None:
        return None
    first = pullback.first
    shape = shape_of(first)
    # The pullback's other results, which its launch makes only as it stores the hook's: none a side of it.
    others = set(pullback.rest)
    made, chain = {first}, []
    for at in range(place + 1, len(jaxpr.eqns)):
        equation = jaxpr.eqns[at]
        if at in held or not any(isinstance(var, jcore.Var) and var in made for var in equation.invars):
            continue
        read = [None if var in others else _side(index, var, shape) for var in equation.invars
                if isinstance(var, jcore.Var) and var not in made]
        laid = [side for side in read if side is not None]
        if (not entrywise(equation.primitive) or equation.effects or len(laid) != len(read)
                or any(shape_of(var) != shape for var in equation.outvars)):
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
    inputs = (*pullback.inputs, *(side.value for side in sided), *leaves)
    at = max([place, *(index.producer[var] + 1 for var in inputs if var in index.producer)])
    if not outputs or any(reader < at for reader in readers):
        return None
    call = functools.partial(pullback.call, tuple(jaxpr.eqns[at] for at, _ in chain), first, sided, outputs,
                             formed)
    # Its identity: the region over the values its equations read (a side's as the program reads it, its
    # broadcast's result), each side's array and the dimensions of the result it spans, and its pullback's.
    bounded = (*pullback.inputs, *(side.read for side in sided), *leaves)
    # Each formed side by its place among the region's (`structure`'s order), so alike layers share a trace.
    key = ("hooked", pullback.identity, tuple((forms.aval(side.value), side.spans) for side in sided),
           tuple((places.index(index.producer[each.read]), each.rows) for each in forming),
           index.structure(bounded, places, (*outputs, *pullback.rest)))
    return Written(places, inputs, (*outputs, *pullback.rest), at, call, key)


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


def _side(index: Index, var: jcore.Var, shape: tuple[int, ...]) -> _Side | None:
    """`var`, a value a consumer of a pullback's result reads beside it, as a side of the hook (`_Side`):
    a broadcast's operand by the dimensions of the result it spans, any other value by its own dimensions,
    either one's unit dimensions a consumer spreads over the result's dropped as the launch reads it (a
    gate's `[t, h, 1]`, however laid out, read as `[t, h]`); a broadcast of a scalar, which no launch lays as
    a side, by its result. None where `var` spreads over the result's shape by no unit dimensions alone."""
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
    return _Side(value, spans, var)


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
