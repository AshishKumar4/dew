"""Recognition at the compile point (docs/design/algebra.md §2 "Fusion", row 4783): a body's regions written
as Dew's kernels where they compute what the kernels' calls compute, as the e-graph proves it.

A family (`ATTENTION`, `NORMS`) is one kind of call the compile point writes: Dew's attention, RMSNorm, its
stream and gated norms, and SwiGLU. Its math is declared once, as the call itself on its portable path
(`implementation='xla'`, attention's `'reference'`), the arithmetic its kernels are held to, so no second
account of it is written here. Around each equation of the family's anchor (a primitive its declaration always
holds: `exp`, `rsqrt`, `logistic`) the family names its candidates (`Candidate`): a call over some of the
body's values (its operands), making some of its values (its results), its static arguments read from the
region's own constants (an epsilon, a softcap, a mask's fill), each choice the call takes tried rather than
assumed. An anchor's candidates go into one e-graph (`_equalities`): the equations of the regions they span
and every candidate's declaration traced over the same operands, made canonical (`normal_form.canonical`) and
held in one term region, so a parameter, a cast or a constant the two share is one term; then saturated under
exactly the rule sets the call's numerics admit (`rules.admitted`: the exact sets alone under the accurate
forms, so a product reordered or a scale moved across one matches only under the fast forms). A candidate
whose every result is in its declaration's e-class, whose region the body reads nothing of but its results
(`_between`), and whose call the family's selector gives a kernel of Dew's (`Candidate.taken`) is the call's,
its region written as the call (`fusion.Written`). Equal, never near: a different constant, cast, axis or
order is another program, and stays as traced. """

from __future__ import annotations

import collections
import functools
import hashlib
import itertools
import math
import weakref
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from egglog import eq
from jax._src import core as jax_core
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew import _cache
from dew._facts import Held
from dew.algebra import SATURATION, engine, forms, fusion, normal_form, rules, terms
from dew.algebra.forms import aval, meshed, typed
from dew.nn.derivative_kinds import marked_call_p
from dew.nn.kernels import generation
from dew.nn.kernels.generation import Choice
from dew.nn.programs import (
    bodies,
    control_flow,
    entrywise,
    equations,
    is_transparent_call,
    purely_called,
    read_by,
)
from dew.nn.sharding import sequence_shards

REACH = 8
"""How far from its anchor a family looks for a candidate's operands and results, in equations: past the
deepest declaration's chain on either side of its anchor."""

SPAN = 64
"""The most equations a candidate's region holds (`_between`): a region reaching further reads a value the
candidate does not bind, and is none."""


class Candidate(NamedTuple):
    """A call the compile point may write for a region of a body: its operands and results as the body holds
    them, the call over the operands making the results (at implementation 'auto', so its kernel is the
    selector's), its declaration (the same call on its portable path), whether the selector gives the call a
    kernel of Dew's, optionally the inner step body (`body`: a `scan_p`'s step jaxpr compared against
    `declared` for recurrence recognition), an optional stable identity (`key`, included in `_region_key` when
    outer proofs filter candidates), and an optional post-match training probe (`training_ok`)."""

    operands: tuple[jcore.Var, ...]
    outputs: tuple[jcore.Var, ...]
    call: Callable
    declared: functools.partial
    taken: Callable[[], bool]
    body: jcore.Jaxpr | None = None
    key: Hashable = None
    training_ok: Callable[[], bool] | None = None


class Family(NamedTuple):
    """A kind of call (`ATTENTION`, `RECURRENCES`, `NORMS`): its anchor primitive and its candidates around
    an equation of it."""
    anchor: jcore.Primitive
    candidates: Callable[[fusion.Index, int], Iterator[Candidate]]


def recognized(jaxpr: jcore.Jaxpr, index: fusion.Index, families: Sequence[Family],
               held: frozenset[int] = frozenset(), *,
               _base: tuple[Hashable, Hashable] | None = None) -> list[fusion.Written]:
    """Every region of `jaxpr` (`index`'s) the e-graph proves computes a family's call and whose call takes
    a kernel of Dew's, written as that call (the module's account): `families` in order (`ATTENTION`,
    `RECURRENCES`, `NORMS`), an anchor's candidates in the order its family names them, the first equal one
    taken, no two regions sharing an equation nor one `held` (a product's epilogue's). Each region's choice
    is held by its family, structure and constant values (`_HELD_REGIONS`). A body's recognition is
    shared by a key its rewrite already proved safe and by its families, never their anchors alone
    (`_HELD_BODIES`). Without that key, discover candidates and reuse their region decisions directly.
    Nested control bodies are searched separately, not anchored at their enclosing equation."""
    if _bound(jaxpr).isdisjoint(family.anchor for family in families):
        return []
    anchors = tuple(_anchors(index, family.anchor) for family in families)
    if held:
        anchors = tuple(tuple(place for place in places if place not in held) for places in anchors)
    if not any(anchors):
        return []
    base = fusion.choice_context(_base)
    body = terms.body_key(jaxpr, cached_only=True)
    if body is None:
        return _recognizing(jaxpr, index, held, families, anchors, _base=base)
    key = (body, held, tuple(map(_family_key, families)), base)

    values = None

    def recognizing() -> list:
        nonlocal values
        written = _recognizing(jaxpr, index, held, families, anchors, _base=base)
        if not written:
            return []
        values = _values(jaxpr)
        positions = {var: place for place, var in enumerate(values)}
        return [_positioned(positions, region) for region in written]

    found = _cache.holding(_HELD_BODIES, key, recognizing, fusion.DECISIONS_HELD)
    if not found:
        return []
    if values is None:
        values = _values(jaxpr)
    return [_placed(values, region) for region in found]


_HELD_BODIES: collections.OrderedDict[Hashable, Held[list]] = collections.OrderedDict()
"""Recognitions by an already keyed body's structure, its families and the context it was weighed in,
positioned (`_positioned`) and held with the facts its probes read. Recognition never keys an entire
body on its own: unrelated nested calls can dominate hashing even for a body with no candidates."""


def _anchors(index: fusion.Index, primitive: jcore.Primitive) -> tuple[int, ...]:
    """All syntactic anchors before a rung's selected products exclude some of them."""
    cached = index.analysis.anchors
    if (found := cached.get(primitive)) is None:
        found = cached[primitive] = tuple(place for place, eqn in enumerate(index.jaxpr.eqns)
                                          if eqn.outvars and _holds(eqn, primitive))
    return found


def _values(jaxpr: jcore.Jaxpr) -> list[jcore.Var]:
    """Body values in positional order: constants, inputs, then outputs of each equation."""
    return [*jaxpr.constvars, *jaxpr.invars, *(var for equation in jaxpr.eqns for var in equation.outvars)]


def _positioned(at: dict[jcore.Var, int], written: fusion.Written) -> tuple:
    """A recognized region with its values replaced by positions, for another body of the same structure."""
    return (written.places, tuple(at[var] for var in written.inputs),
            tuple(at[var] for var in written.outputs), written.at, written.call, written.key)


def _placed(values: list[jcore.Var], held: tuple) -> fusion.Written:
    """A positioned recognition (`_positioned`) in the current body's own values."""
    places, inputs, outputs, at, call, key = held
    return fusion.Written(places, tuple(values[place] for place in inputs),
                          tuple(values[place] for place in outputs), at, call, key)


def _recognizing(jaxpr: jcore.Jaxpr, index: fusion.Index, held: frozenset[int], families: Sequence[Family],
                 anchors: Sequence[tuple[int, ...]], *,
                 _base: tuple[Hashable, Hashable] | None = None) -> list[fusion.Written]:
    """`recognized`'s search."""
    accurate = generation.numerics().forms == "accurate"
    found: list[fusion.Written] = []
    claimed: set[int] = set(held)
    for family, local in zip(families, anchors, strict=True):
        for place in local:
            if place in claimed:
                continue
            spans = [(candidate, places) for candidate in family.candidates(index, place)
                     if (places := _between(index, candidate.operands, candidate.outputs)) is not None
                     and not claimed & set(places)]
            written = _first_equal(jaxpr, index, family, spans, accurate, _base=_base)
            if written is not None:
                found.append(written)
                claimed.update(written.places)
    return found


def _first_equal(jaxpr: jcore.Jaxpr, index: fusion.Index, family: Family,
                 spans: Sequence[tuple[Candidate, tuple[int, ...]]], accurate: bool, *,
                 _base: tuple[Hashable, Hashable] | None = None) -> fusion.Written | None:
    """The first of an anchor's candidates whose call takes a kernel of Dew's and whose region the e-graph
    proves computes it, written as its call; None where none is. Its regions are weighed in the order their
    first candidates come, each once: which of its candidates is equal and taken (`_chosen`), held by the
    region's structure and the values of the constants it reads (`_region_key`), its candidates in one
    e-graph (`_equalities`) built only where one of its calls takes a kernel."""
    regions: dict[tuple[int, ...], list[Candidate]] = {}
    for candidate, places in spans:
        regions.setdefault(places, []).append(candidate)
    for places, members in regions.items():
        key = _region_key(jaxpr, index, family, places, members[0].outputs, accurate, members,
                          _base=_base)

        def chose(places=places, members=members):
            # Its probes' routes are no program's: the routes a block collects are the kernels it runs.
            with generation.routes(alone=True):
                return _chosen(index, places, members, accurate)
        chosen = _cache.holding(_HELD_REGIONS, key, chose, fusion.DECISIONS_HELD)
        if chosen is not None:
            candidate = members[chosen]
            # Its call's identity: the region's (its structure and its constants' values) and the candidate.
            return fusion.Written(places, candidate.operands, candidate.outputs, places[-1], candidate.call,
                                  ("recognized", key, chosen))
    return None


_HELD_REGIONS: collections.OrderedDict[Hashable, Held[int | None]] = collections.OrderedDict()
"""Each region's chosen call (`_chosen`) by `_region_key`, with the facts its probes read
(`_cache.holding`), the latest `fusion.DECISIONS_HELD` held: every layer of a stack weighs its norm
once."""


def _region_key(jaxpr: jcore.Jaxpr, index: fusion.Index, family: Family, places: tuple[int, ...],
                outputs: Sequence[jcore.Var], accurate: bool, members: Sequence[Candidate], *,
                _base: tuple[Hashable, Hashable] | None = None) -> Hashable:
    """What a region's choice reads: the family its candidates are of (its choice an index into them), its
    structure (`program.structure`, every value it reads an input), the values of the constants among them
    (`_digest`: a statistic's divisor, an epsilon held as an array), the ordered candidate identities
    (`Candidate.key`, distinguishing regions whose outer proofs drop candidates), the numerics' forms, and the
    context its kernels are chosen in (`fusion.choice_context`)."""
    inputs = fusion.region_inputs(jaxpr, places)
    held = tuple(_digest(index.consts[var]) if var in index.consts else None for var in inputs)
    candidate_keys = tuple(candidate.key for candidate in members)
    structure = index.structure(inputs, places, outputs)
    return _family_key(family), structure, held, candidate_keys, accurate, fusion.choice_context(_base)


def _family_key(family: Family) -> Hashable:
    """A family as a held recognition's key reads it (`recognized`, `_region_key`): its anchor and its
    candidates' provider by identity (`_cache.Same`: a registered family's module-level function, the same
    every trace; any callable, hashable or not)."""
    return family.anchor, _cache.Same(family.candidates)


def _digest(value) -> Hashable:
    """A constant by its type and bits (`terms.held_bits`: a typed PRNG key's its key data); a traced one (a
    value an enclosing trace closes over) or a non-addressable global shard, which holds no local host bits,
    by its type alone."""
    if isinstance(value, jax_core.Tracer):
        return value.aval
    if isinstance(value, jax.Array) and not value.is_fully_addressable:
        return "non_addressable", value.aval
    dtype, array = terms.held_bits(value)
    return dtype, array.shape, hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _training_ok(candidate: Candidate) -> bool:
    """Whether `candidate` has no post-match training probe or its training probe passes."""
    return candidate.training_ok is None or candidate.training_ok()


def _chosen(index: fusion.Index, places: tuple[int, ...], members: Sequence[Candidate],
            accurate: bool) -> int | None:
    """The first of one region's candidates whose call takes a kernel, which the e-graph proves equal to the
    region (`_equalities`, of the taken ones alone), and whose post-match training probe holds (`training_ok`,
    checked only after equivalence is proven so rejected candidates stage no VJP); None where none is. A
    candidate equal to the region as written is decided there, taken or refused by its probe; the e-graph
    weighs only the rest, so one refused hides none equal only after saturation (row 14103)."""
    undecided = []
    for number, candidate in enumerate(members):
        if not candidate.taken():
            continue
        if not _equalities(index, [(candidate, places)], accurate, saturating=False)[0]:
            undecided.append(number)
        elif _training_ok(candidate):
            return number
    if not undecided:
        return None
    equal = _equalities(index, [(members[number], places) for number in undecided], accurate)
    return next((number for number, same in zip(undecided, equal, strict=True)
                 if same and _training_ok(members[number])), None)


def _holds(equation: jcore.JaxprEqn, primitive: jcore.Primitive) -> bool:
    """Whether `equation` binds `primitive`, is it (`_read_as`: Dew's one logistic), or is a transparent call
    (`purely_called`, as a jit `jax.nn.silu` traces holds its sigmoid) or JAX's softmax
    (`forms.softmax_primal`: its rule the softmax's derivative, which the call of Dew's written in its
    place computes itself, on par) whose body does: never control flow or barriers (`scan`, `while`, `cond`,
    `remat`, `custom_vjp`), whose bodies are searched apart (row 12465)."""
    if (read := _read_as(equation)) is not None:
        return read is primitive
    if equation.primitive is primitive:
        return True
    body = purely_called(equation) or forms.softmax_primal(equation)
    return body is not None and primitive in _bound(body)


def _binds(equation: jcore.JaxprEqn, primitives: Sequence[jcore.Primitive]) -> bool:
    """Whether `equation` binds one of `primitives`, at any depth of the programs it nests (`_bound`), one
    operation of Dew's read as that operation alone (`_read_as`)."""
    if (read := _read_as(equation)) is not None:
        return read in primitives
    if (softmax := forms.softmax_primal(equation)) is not None:
        return not _bound(softmax).isdisjoint(primitives)
    return equation.primitive in primitives or any(
        not _bound(body).isdisjoint(primitives) for body in bodies(equation))


def _read_as(equation: jcore.JaxprEqn) -> jcore.Primitive | None:
    """The operation `equation` is where it is one of Dew's, read as the normal form reads it
    (`normal_form.stated_primitive`): a marked span stating it, or Dew's own declaration of it, a declared
    derivative whose primal is a single span of the kind the binder binds Dew's logistic in
    (`activations.LOGISTIC_KIND`, `derivatives.bound_kind`), whose rule is no barrier (`BARRIERS`): the call
    written in its place differentiates it alike (`precision.logistic_and_slope`). None for any other
    equation, one declared with another rule among them: a fused call would drop that rule. Train 1026's
    review: Dew's silu hid a SwiGLU's sigmoid from its anchor and barred its region."""
    if (stated := normal_form.stated_primitive(equation)) is not None:
        return stated
    if equation.primitive is not jcore.primitives.custom_jvp_call_p:
        return None
    primal = equation.params["call_jaxpr"].jaxpr
    if len(primal.eqns) != 1 or list(primal.outvars) != list(primal.eqns[0].outvars):
        return None
    from dew.nn.activations import LOGISTIC_KIND

    (span,) = primal.eqns
    if span.primitive is not marked_call_p or span.params["kind"] != LOGISTIC_KIND:
        return None
    return normal_form.stated_primitive(span)


def _bound(jaxpr: jcore.Jaxpr) -> frozenset[jcore.Primitive]:
    """The primitives `jaxpr` binds, at any depth of the programs it nests, found once a program
    (`_HELD_BOUND`): a step's bodies nest (a checkpoint's layer, its calls, their derivatives), and each
    level is asked of every program beneath it, which walked anew for each equation above grew with the
    nesting's depth times the program's size. The programs beneath it are read innermost first from a
    stack of this function's own, so their nesting's depth takes none of the interpreter's."""
    if (found := _HELD_BOUND.get(jaxpr)) is not None:
        return found
    pending = [jaxpr]
    scanned: dict[int, tuple[frozenset[jcore.Primitive], list[jcore.Jaxpr]]] = {}
    while pending:
        program_ = pending[-1]
        if program_ in _HELD_BOUND:
            pending.pop()
            continue
        if (entry := scanned.get(id(program_))) is None:
            own: set[jcore.Primitive] = set()
            nested: list[jcore.Jaxpr] = []
            for equation in program_.eqns:
                # One operation of Dew's is that operation alone (`_read_as`), its spans' insides unread.
                if (read := _read_as(equation)) is not None:
                    own.add(read)
                else:
                    own.add(equation.primitive)
                    if equation.params:
                        nested.extend(bodies(equation))
            entry = scanned[id(program_)] = (frozenset(own), nested)
        own_prims, nested = entry
        unread = [body for body in nested if body not in _HELD_BOUND]
        if unread:
            pending.extend(unread)
            continue
        _HELD_BOUND[program_] = own_prims.union(*(_HELD_BOUND[body] for body in nested))
        pending.pop()
    return _HELD_BOUND[jaxpr]


_HELD_BOUND: weakref.WeakKeyDictionary[jcore.Jaxpr, frozenset[jcore.Primitive]] = weakref.WeakKeyDictionary()
"""Each program's primitives (`_bound`), held while the program lives."""


def _between(index: fusion.Index, operands: Sequence[jcore.Var],
             outputs: Sequence[jcore.Var]) -> tuple[int, ...] | None:
    """The places of the equations computing `outputs` from `operands` and constants, in body order: None
    where they read another value of the body than the operands (an unbound input), hold more than `SPAN`
    equations, hold an effect or an equation that changes a derivative (`BARRIERS`, at any depth of the
    programs they nest: neither does the call written in their place), make a value the body reads outside
    them but the outputs, or make an output a reader outside reads before the region's last equation."""
    places: set[int] = set()
    frontier = [var for var in outputs if var not in operands]
    bound = set(operands)
    while frontier:
        var = frontier.pop()
        place = index.producer.get(var)
        if place is None:
            if var not in index.consts:
                return None
            continue
        if place in places:
            continue
        places.add(place)
        if len(places) > SPAN:
            return None
        frontier += [atom for atom in index.jaxpr.eqns[place].invars
                     if isinstance(atom, jcore.Var) and atom not in bound]
    made, last = set(outputs), max(places, default=-1)
    for place in places:
        equation = index.jaxpr.eqns[place]
        if equation.effects or _binds(equation, BARRIERS):
            return None
        for var in index.jaxpr.eqns[place].outvars:
            outside = index.readers[var] - places
            if var not in made and (var in index.escaping or outside):
                return None
            # A result is written where the region's last equation stood (`fusion._spliced`): a reader
            # outside the region before it would read it before it is made.
            if var in made and any(reader < last for reader in outside):
                return None
    return tuple(sorted(places))


BARRIERS = (jcore.primitives.custom_jvp_call_p, jcore.primitives.custom_vjp_call_p,
            jcore.primitives.custom_vmap_p, jcore.primitives.remat_p)
"""The equations a region the compile point writes never holds: a program's own derivative or batching rule,
which the call written in its place would not keep (but Dew's one logistic's, read as the logistic it is,
`_read_as`), and a checkpoint (`jax.checkpoint`), whose boundary
decides what a derivative saves, which a call written across it would remove (§6.2: rewriting stays within
remat boundaries). Its body is searched apart, as every program a call holds is. A gradient's stop is no
barrier but no identity either
(`VALUE_IDENTITIES`): it stays its own equation, so a region matches a declaration only where the declaration
stops the same value, and a stop on a call's operand stays outside the call."""


def _check_joint(closed: jcore.Jaxpr, widths: Sequence[int], accurate: bool, *,
                 saturating: bool = True) -> list[bool]:
    """Compare program outputs against declared outputs in canonical form `closed`, falling back to e-graph
    saturation under `rules.admitted(accurate)` only when no candidate matches directly."""
    written = [_atom_key(atom) for atom in closed.jaxpr.outvars]
    shared, program_at = [], 0
    declared_at = sum(widths)
    for width in widths:
        shared.append(written[program_at:program_at + width] == written[declared_at:declared_at + width])
        program_at += width
        declared_at += width
    if any(shared):
        first = next(index for index, matched in enumerate(shared) if matched)
        return [number == first for number in range(len(widths))]
    if not saturating:
        return shared
    region = terms.region(closed)
    admitted = rules.admitted(accurate)
    # Each output's term, the program's results first, then each declaration's in the same order.
    terms_made = region.outputs
    equal, program_at = [], 0
    declared_at = sum(widths)
    with engine.fresh_graph(rules.FACTS, *(sets.ruleset for sets in admitted)) as graph:
        engine.graphed(region, graph)
        engine.saturate(graph, region, admitted, SATURATION, facts_settled=True)
        for width in widths:
            pairs = [(terms_made[program_at + n], terms_made[declared_at + n]) for n in range(width)]
            equal.append(all(ours is not None and theirs is not None and graph.check_bool(eq(ours).to(theirs))
                             for ours, theirs in pairs))
            program_at += width
            declared_at += width
    return equal


def _equalities(index: fusion.Index, spans: Sequence[tuple[Candidate, tuple[int, ...]]],
                accurate: bool, *, saturating: bool = True) -> list[bool]:
    """Whether each candidate's results are its declaration's, in one e-graph of every span's equations and
    every declaration, saturated under the rule sets the numerics admit (the module's account). Where a
    candidate's results are already its declaration's own values in the normal form
    (`normal_form.canonical`: one term, which every rule set admits), that candidate is equal and the rest are
    not weighed: no e-graph is built; nor where not `saturating`, which weighs that alone."""
    if not spans:
        return []
    if (scan_body := spans[0][0].body) is not None:
        step_inputs = tuple(scan_body.invars)
        run_body = jcore.jaxpr_as_fun(scan_body)

        def joint_body(*values):
            ours = list(run_body(*values))
            computed = [val for _ in spans for val in ours]
            for candidate, _ in spans:
                computed += _declaration(candidate, step_inputs)(*values)
            return computed

        with meshed(step_inputs):
            closed = normal_form.canonical(jax.make_jaxpr(joint_body)(*(typed(var) for var in step_inputs)))
        return _check_joint(closed, [len(scan_body.outvars)] * len(spans), accurate, saturating=saturating)
    places = sorted(set().union(*(set(span) for _, span in spans)))
    made = {var for place in places for var in index.jaxpr.eqns[place].outvars}
    inputs = list(dict.fromkeys(atom for place in places for atom in index.jaxpr.eqns[place].invars
                                if isinstance(atom, jcore.Var) and atom not in made
                                and atom not in index.consts))
    inputs += [var for candidate, _ in spans for var in candidate.operands if var not in made
               and var not in inputs]
    wanted = list(dict.fromkeys(var for candidate, _ in spans for var in (*candidate.operands,
                                                                         *candidate.outputs)))
    run, consts = _window(index, places, inputs, wanted)

    def joint(*values):
        held = dict(zip(wanted, run(*consts, *values), strict=True))
        computed = [held[var] for candidate, _ in spans for var in candidate.outputs]
        for candidate, _ in spans:
            computed += _declaration(candidate)(*(held[var] for var in candidate.operands))
        return computed

    with meshed(inputs):
        closed = normal_form.canonical(jax.make_jaxpr(joint)(*(typed(var) for var in inputs)))
    return _check_joint(closed, [len(candidate.outputs) for candidate, _ in spans], accurate,
                        saturating=saturating)


def _atom_key(atom) -> Hashable:
    """An output of a canonical program as its value: the variable itself, or a literal's value."""
    return terms.literal_key(atom) if isinstance(atom, jcore.Literal) else atom


_DECLARATIONS: collections.OrderedDict[Hashable, Held[Callable]] = collections.OrderedDict()
"""Each declaration traced once (`_declaration`), by its call, its choices and its operands' types, the latest
`fusion.DECISIONS_HELD` held: every norm of a stack weighs the same declaration."""


def _declaration(candidate: Candidate, operands: Sequence[jcore.Var] | None = None) -> Callable:
    """`candidate`'s declaration as its traced program over `operands`' types (or `candidate.operands`), run
    over values to its results' leaves, each of Dew's choices by the platform its default branch
    (`forms.inlined`); traced once for each call, choices and types (`_DECLARATIONS`)."""
    declared = candidate.declared
    function = declared.func
    args = candidate.operands if operands is None else tuple(operands)
    cells = tuple(cell.cell_contents for cell in function.__closure__ or ())
    keywords = tuple(sorted((function.__kwdefaults__ or {}).items()))
    key = (function.__code__, _typed(function.__defaults__), _typed(keywords), _typed(cells),
           _typed(tuple(sorted(declared.keywords.items()))), _typed(args))

    def traced() -> Callable:
        # Dew's own choices by the platform read as their default branch (`forms.inlined`): its product under
        # a wide arithmetic is the product a program writes; a program's own choices stay as written.
        with meshed(args):
            written = jax.make_jaxpr(lambda *values: jax.tree.leaves(forms.inlined(declared)(*values)))(
                *(typed(var) for var in args))
        return jcore.jaxpr_as_fun(written)
    return _cache.holding(_DECLARATIONS, key, traced, fusion.DECISIONS_HELD)


def _typed(value) -> Hashable:
    """`value` as a declaration's key reads it: a body's value by its type, a sequence item by item."""
    if isinstance(value, jcore.Var):
        return value.aval
    if isinstance(value, (tuple, list)):
        return tuple(_typed(entry) for entry in value)
    return value


def _window(index: fusion.Index, places: Sequence[int], inputs: Sequence[jcore.Var],
            outputs: Sequence[jcore.Var]) -> tuple[Callable, list]:
    """The equations at `places` as a function of the body's constants they read, then `inputs`, making
    `outputs`, and those constants' values: its constants passed as its leading arguments, as a program
    closing over them computes them."""
    held = [var for var in index.consts if _reads(index, places, var)]
    win_debug = (index.jaxpr.debug_info._replace(arg_names=None, result_paths=None)
                 if index.jaxpr.debug_info is not None
                 else jcore.DebugInfo("algebra_recognize", "window", None, None))
    window = jcore.Jaxpr([], [*held, *inputs], list(outputs), [index.jaxpr.eqns[place] for place in places],
                         debug_info=win_debug)
    return jcore.jaxpr_as_fun(jcore.Jaxpr(window, [])), [index.consts[var] for var in held]


def _reads(index: fusion.Index, places: Sequence[int], var: jcore.Var) -> bool:
    """Whether an equation at `places` reads `var`."""
    return bool(index.readers[var] & set(places))


def _forward(index: fusion.Index, var: jcore.Var, reach: int = REACH) -> dict[jcore.Var, int]:
    """The values `var` reaches within `reach` equations, with their distance (`_walked`)."""
    return _walked(index, "forward", var, reach)


def _walked_forward(index: fusion.Index, var: jcore.Var, reach: int,
                    allowed: frozenset[int] | None = None) -> dict[jcore.Var, int]:
    """`_forward`'s walk, stopping at barriers (`_barriers`) and outside `allowed` when given."""
    found, frontier = {var: 0}, collections.deque([var])
    eqns, readers, barriers = index.jaxpr.eqns, index.readers, _barriers(index)
    while frontier:
        value = frontier.popleft()
        depth = found[value]
        if depth == reach:
            continue
        nxt = depth + 1
        for place in readers[value]:
            if place in barriers or (allowed is not None and place not in allowed):
                continue
            for out in eqns[place].outvars:
                if out not in found:
                    found[out] = nxt
                    frontier.append(out)
    return found


def _backward(index: fusion.Index, var: jcore.Var, reach: int = REACH) -> dict[jcore.Var, int]:
    """The values `var` is made from within `reach` equations, with their distance (`_walked`)."""
    return _walked(index, "backward", var, reach)


def _walked(index: fusion.Index, direction: str, var: jcore.Var, reach: int) -> dict[jcore.Var, int]:
    """A walk from `var` in `direction` within `reach` equations, walked once a body and held on its index:
    every candidate of an anchor walks from the same rows and results again."""
    if (direction, var, reach) not in index.walks:
        allowed = _entrywise_places(index) if direction.startswith("entrywise_") else None
        walk = _walked_forward if direction.endswith("forward") else _walked_back
        index.walks[direction, var, reach] = walk(index, var, reach, allowed)
    return index.walks[direction, var, reach]


def _walked_back(index: fusion.Index, var: jcore.Var, reach: int,
                 allowed: frozenset[int] | None = None) -> dict[jcore.Var, int]:
    """`_backward`'s walk, stopping at barriers (`_barriers`) and outside `allowed` when given."""
    found, frontier = {var: 0}, collections.deque([var])
    eqns, producer, barriers = index.jaxpr.eqns, index.producer, _barriers(index)
    while frontier:
        value = frontier.popleft()
        place = producer.get(value)
        if (place is None or found[value] == reach or place in barriers
                or (allowed is not None and place not in allowed)):
            continue
        nxt = found[value] + 1
        for atom in eqns[place].invars:
            if isinstance(atom, jcore.Var) and atom not in found:
                found[atom] = nxt
                frontier.append(atom)
    return found


def _extras(index: fusion.Index, row: jcore.Var | Sequence[jcore.Var], output: jcore.Var, most: int, *,
            reach: int = 2 * REACH, reached: Sequence[dict[jcore.Var, int]] | None = None
            ) -> list[jcore.Var] | None:
    """The values beside `row` (one value, or several: attention's query, keys and values) the equations
    from it to `output` read: each a value of the body made from neither it nor constants alone (a weight,
    a gate, a branch, a bias), in the order first read; None where `output` is not made from every one,
    where it crosses a barrier or exceeds `SPAN` equations (`_between` refuses both), or where it reads
    more than `most`, which no caller takes. Made from a row is read as far as `reach` (default twice
    `REACH`, or tighter where the caller's anchor bounds the subgraph, e.g. `_swiglus`)."""
    rows = (row,) if isinstance(row, jcore.Var) else tuple(row)
    walks = [_forward(index, source, reach) for source in rows] if reached is None else reached
    if not all(output in found for found in walks):
        return None
    descendants = walks[0] if len(walks) == 1 else set().union(*walks)
    consts, barriers = _constants(index), _barriers(index)
    eqns, producer = index.jaxpr.eqns, index.producer
    extras: dict[jcore.Var, None] = {}
    seen: set[jcore.Var] = set()
    places: set[int] = set()
    frontier = [output]
    while frontier:
        var = frontier.pop()
        if var in seen or var in rows:
            continue
        seen.add(var)
        if var not in descendants and var not in consts:
            extras[var] = None
            if len(extras) > most:
                return None
            continue
        place = producer.get(var)
        if place is not None:
            if place in barriers:
                return None
            if place not in places:
                places.add(place)
                if len(places) > SPAN:
                    return None
                frontier.extend(atom for atom in eqns[place].invars if isinstance(atom, jcore.Var))
    return list(extras)


def _constant(index: fusion.Index, var: jcore.Var) -> bool:
    """Whether `var` is made from the body's constants and literals alone (a mask of iotas, a table it
    closed over): read from the body's constant values, found once a body (`_constants`)."""
    return var in _constants(index)


def _constants(index: fusion.Index) -> frozenset[jcore.Var]:
    """The values of the body `index` reads made from its constants and literals alone, in one pass over its
    equations in order, found once a body and held on its index."""
    if index.constants is None:
        found: set[jcore.Var] = set(index.consts)
        for equation in index.jaxpr.eqns:
            if all(isinstance(atom, jcore.Literal) or atom in found for atom in equation.invars):
                found.update(equation.outvars)
        index.constants = frozenset(found)
    return index.constants


def _barriers(index: fusion.Index) -> frozenset[int]:
    """Places of equations no recognized region may hold (effects or `BARRIERS`), cached once on `index`."""
    if index.analysis.barriers is None:
        index.analysis.barriers = frozenset(
            place for place, equation in enumerate(index.jaxpr.eqns)
            if equation.effects or _binds(equation, BARRIERS))
    return index.analysis.barriers


_UNIT_LAYOUTS = (jax.lax.reshape_p, jax.lax.squeeze_p, jax.lax.broadcast_in_dim_p)
"""Layout primitives that may insert or remove unit axes around an activation (`normal_form._erased`)."""


def _unit_layout(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` only inserts or removes size-1 axes without changing non-unit extents."""
    if equation.primitive not in _UNIT_LAYOUTS or len(equation.invars) != 1 or len(equation.outvars) != 1:
        return False
    source = equation.invars[0]
    if not isinstance(source, jcore.Var):
        return False
    return (tuple(d for d in aval(source).shape if d != 1)
            == tuple(d for d in aval(equation.outvars[0]).shape if d != 1))


def _entrywise_eqn(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` computes one elementwise result: a direct entrywise primitive, a unit-axis-only
    layout (`_unit_layout`), Dew's stated entrywise operation (`_read_as`), or a transparent call
    (`purely_called`, e.g. `jax.nn.silu`) whose body binds only entrywise primitives, nested transparent
    calls, or unit-axis layouts."""
    if len(equation.outvars) != 1:
        return False
    if (read := _read_as(equation)) is not None:
        return entrywise(read)
    if entrywise(equation.primitive) or _unit_layout(equation):
        return True
    body = purely_called(equation)
    if body is None:
        return False
    bound = _bound(body)
    return bool(bound) and all(
        entrywise(p) or is_transparent_call(p) or p in _UNIT_LAYOUTS for p in bound)


def _entrywise_places(index: fusion.Index) -> frozenset[int]:
    """Places of single-output, barrier-free elementwise equations (`_entrywise_eqn`), cached on `index`."""
    if index.analysis.entrywise is None:
        barriers = _barriers(index)
        index.analysis.entrywise = frozenset(
            place for place, equation in enumerate(index.jaxpr.eqns)
            if place not in barriers and _entrywise_eqn(equation))
    return index.analysis.entrywise


def _scalar_anchor(index: fusion.Index, place: int) -> bool:
    """Whether `place` can anchor a single-value recognition (`_norms`, `_attentions`): not a barrier,
    making one output, and (when a nested call) binding no matrix product or control flow whose body is
    searched apart (row 12465)."""
    if place in _barriers(index):
        return False
    equation = index.jaxpr.eqns[place]
    if len(equation.outvars) != 1:
        return False
    body = purely_called(equation) or forms.softmax_primal(equation)
    if body is None:
        return True
    return not any(p is jax.lax.dot_general_p or control_flow(p) for p in _bound(body))


def _scalars(index: fusion.Index, places: Sequence[int],
             primitives: Sequence[jcore.Primitive]) -> list[float]:
    """The scalar floating constants the equations at `places` binding one of `primitives` read, each once:
    the static arguments a family's call may take (an epsilon a sum adds). A traced one (a value an enclosing
    trace closes over) holds no number until it runs, so no call takes it as its own (`_digest`)."""
    found: dict[float, None] = {}
    for place in places:
        if index.jaxpr.eqns[place].primitive not in primitives:
            continue
        for atom in index.jaxpr.eqns[place].invars:
            value = atom.val if isinstance(atom, jcore.Literal) else index.consts.get(atom)
            if isinstance(value, jax_core.Tracer):
                continue
            if value is not None and np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype,
                                                                            jnp.floating):
                found[float(value)] = None
    return list(found)


def _norms(index: fusion.Index, place: int) -> Iterator[Candidate]:
    """An RMSNorm's candidates around the inverse square root at `place` (Dew's `rms_normalized`, its stream
    and gated norms: `dew.nn.norms`): each row it is made from and each value it makes of the row's shape, the
    row's other operands bound by their shapes (a weight of the row's width, a gate of its shape), the
    region's scalar constants each an epsilon, and the call's choices (the weight's offset, its side of the
    cast, the gate's activation) each tried; the earliest row and the latest result first, so the largest
    region the e-graph proves is the one written. A row is a value its statistic's sum is made from by
    equations of one operand each (a cast, a square: `_summed_rows`). A row made by a sum the body reads on
    is tried as a
    stream's too, the sum among the results. The weight's side of the cast and its association (folded
    into the inverse first, Flax's `x (r w)`, `weight_first`) are each the call's own choices."""
    if not _scalar_anchor(index, place):
        return
    anchor = index.jaxpr.eqns[place].outvars[0]
    rows = _summed_rows(index, anchor)
    if not rows:
        return
    outputs_by_shape: dict[tuple[int, ...], list[jcore.Var]] = collections.defaultdict(list)
    for _, var in sorted(((distance, var) for var, distance in _forward(index, anchor).items()
                          if var is not anchor and aval(var).ndim >= 1), key=lambda pair: -pair[0]):
        made = aval(var)
        if jnp.issubdtype(made.dtype, jnp.floating):
            outputs_by_shape[made.shape].append(var)
    for row in rows:
        matched = outputs_by_shape.get(aval(row).shape)
        if not matched:
            continue
        descendants = _forward(index, row, 2 * REACH)
        for output in matched:
            if output not in descendants:
                continue
            found = _extras(index, row, output, most=2, reached=(descendants,))
            if found is None:
                continue
            width = aval(row).shape[-1]
            for extras in itertools.product(*(_chain(index, var) for var in found)):
                weights = [var for var in extras if aval(var).shape == (width,)]
                gates = [var for var in extras if aval(var).shape == aval(row).shape]
                if len(weights) > 1 or len(gates) > 1 or len(weights) + len(gates) != len(extras):
                    continue
                epsilons = _scalars(index, _between(index, (row, *extras), (output,)) or (),
                                    (jax.lax.add_p,))
                yield from _norm_candidates(index, row, output, weights[0] if weights else None,
                                            gates[0] if gates else None, epsilons)


def _norm_candidates(index: fusion.Index, row: jcore.Var, output: jcore.Var, weight: jcore.Var | None,
                     gate: jcore.Var | None, epsilons: Sequence[float]) -> Iterator[Candidate]:
    """`_norms`' candidates over one row and result (the module's account)."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.norms import gated_rms_normalized, stream_rms_normalized

    dtype = aval(output).dtype
    if gate is not None:
        for epsilon, activation in itertools.product(epsilons, ("silu", "sigmoid")):
            def gated(x, g, *weight_, epsilon=epsilon, activation=activation, implementation='auto'):
                return gated_rms_normalized(x, g, weight_[0] if weight_ else None, epsilon, dtype,
                                            activation, implementation=implementation)

            yield Candidate((row, gate, *([weight] if weight is not None else [])), (output,), gated,
                            functools.partial(gated, implementation='xla'),
                            lambda activation=activation: norm_swiglu.gated_rms_kernel(
                                "auto", typed(row), typed(gate), None if weight is None else typed(weight),
                                dtype, activation) == "pallas")
        return
    added = index.producer.get(row)
    streams: list[tuple[jcore.Var, ...] | None] = [None]
    if added is not None and index.jaxpr.eqns[added].primitive is jax.lax.add_p:
        summands = tuple(atom for atom in index.jaxpr.eqns[added].invars if isinstance(atom, jcore.Var))
        if len(summands) == 2 and all(aval(atom).shape == aval(row).shape for atom in summands):
            streams.insert(0, summands)
    # (offset, after_cast, weight_first): the weight folded into the inverse first (Flax's) takes no cast.
    choices: list[tuple[bool, ...]] = [(False, False, False)] if weight is None else [
        choice for choice in itertools.product((False, True), repeat=3) if not (choice[1] and choice[2])]
    for stream, epsilon, (offset, after_cast, first) in itertools.product(streams, epsilons, choices):
        def normed(x, *rest, stream=stream, epsilon=epsilon, offset=offset, after_cast=after_cast,
                   first=first, implementation='auto'):
            branch, rest = (rest[0], rest[1:]) if stream is not None else (None, rest)
            summed, normalized = stream_rms_normalized(x, branch, rest[0] if rest else None, epsilon, dtype,
                                                       offset, after_cast, fp32_statistics=True,
                                                       weight_first=first, implementation=implementation)
            return (summed, normalized) if stream is not None else normalized

        operands = (*(stream if stream is not None else (row,)), *([weight] if weight is not None else []))
        outputs = (row, output) if stream is not None else (output,)

        def taken(stream=stream) -> bool:
            return norm_swiglu.rms_kernel("auto", typed(row), None if weight is None else typed(weight),
                                          dtype, fp32_statistics=True,
                                          branch=None if stream is None else typed(stream[1])) == "pallas"

        yield Candidate(operands, outputs, normed, functools.partial(normed, implementation='xla'), taken)


def _swiglus(index: fusion.Index, place: int) -> Iterator[Candidate]:
    """A SwiGLU's candidates around the sigmoid at `place` (`dew.nn.activations.gated_product`): each gate it
    is made from and each value it makes of the gate's shape, the up projection the one other operand of
    that shape; or one packed projection `[..., 2, H]` both are read from, its two halves its operands'
    sources (`packed_gated_product`)."""
    from dew.nn.activations import gated_hook, gated_product, packed_gated_product
    from dew.nn.kernels import norm_swiglu

    # The selected Pallas kernel rounds by narrowing casts, not XLA's reduce_precision.
    def cast_pair(g, u, dtype):
        return gated_hook("swiglu")(g, u).astype(dtype)

    def cast_packed(gate_up, dtype):
        return cast_pair(gate_up[..., 0, :], gate_up[..., 1, :], dtype)

    if place not in _entrywise_places(index):
        return
    anchor = index.jaxpr.eqns[place].outvars[0]
    gates = sorted(((distance, var)
                    for var, distance in _walked(index, "entrywise_backward", anchor, 3).items()
                    if var is not anchor and aval(var).ndim >= 1), key=lambda pair: -pair[0])
    if not gates:
        return
    outputs_by_shape: dict[tuple[int, ...], list[jcore.Var]] = collections.defaultdict(list)
    for _, var in sorted(((distance, var)
                          for var, distance in _walked(index, "entrywise_forward", anchor, 4).items()
                          if var is not anchor and aval(var).ndim >= 1), key=lambda pair: -pair[0]):
        outputs_by_shape[aval(var).shape].append(var)
    for _, gate in gates:
        matched = outputs_by_shape.get(aval(gate).shape)
        if not matched:
            continue
        # Every SwiGLU equation between `gate` and `output` is elementwise within `REACH` hops, avoiding
        # cross-layer / cross-projection fanout on deep models (row 12465).
        descendants = _walked(index, "entrywise_forward", gate, REACH)
        for output in matched:
            if output not in descendants:
                continue
            extras = _extras(index, gate, output, most=1, reach=REACH, reached=(descendants,))
            if extras is None or len(extras) != 1:
                continue
            ups = [var for var in _chain(index, extras[0]) if aval(var).shape == aval(gate).shape]
            if not ups:
                continue
            up, dtype = ups[-1], aval(output).dtype
            packed = _packed(index, gate, up)
            if packed is not None:
                def halves(gate_up, implementation='auto', dtype=dtype):
                    made = packed_gated_product("swiglu", implementation=implementation)(gate_up)
                    return made.astype(dtype)

                yield Candidate((packed,), (output,), halves, functools.partial(cast_packed, dtype=dtype),
                                lambda packed=packed: norm_swiglu.packed_swiglu_kernel(
                                    "auto", typed(packed)) == "pallas")

            def product(g, u, implementation='auto', dtype=dtype):
                return gated_product("swiglu", implementation=implementation)(g, u).astype(dtype)

            yield Candidate((gate, up), (output,), product, functools.partial(cast_pair, dtype=dtype),
                            lambda gate=gate, up=up: norm_swiglu.swiglu_kernel(
                                "auto", typed(gate), typed(up)) == "pallas")


def _packed(index: fusion.Index, gate: jcore.Var, up: jcore.Var) -> jcore.Var | None:
    """The one value `[..., 2, H]` `gate` and `up` are each read from by a layout alone (a slice, a squeeze,
    an index), where both are; else None."""
    sources = []
    for var in (gate, up):
        made = [value for value, _ in _backward(index, var, 3).items()
                if aval(value).shape == (*aval(gate).shape[:-1], 2, aval(gate).shape[-1])]
        sources.append(made)
    shared = [var for var in sources[0] if var in sources[1]]
    return shared[0] if shared else None


def _chain(index: fusion.Index, var: jcore.Var, reach: int = 3) -> list[jcore.Var]:
    """`var` and the values it is made from by up to `reach` equations of one non-constant operand each (a
    cast, a layout, an activation), nearest first: the values an operand a region reads may be bound as,
    the call's own casts and layouts of it the region's equations (a weight cast and broadcast along the
    rows, a gate's activation)."""
    return _sources(index, var, reach)[::-1]


def _summed_rows(index: fusion.Index, anchor: jcore.Var) -> list[jcore.Var]:
    """The rows an inverse square root's statistic may be read from, farthest first: for each sum of a value
    of at least one axis among the anchor's sources (`_backward`), that value and the values it is made from
    by equations of one non-constant operand each (a cast, a square, a layout: `_sources`), those of the
    summed value's shape."""
    rows: dict[jcore.Var, None] = {}
    for var in _backward(index, anchor):
        made = index.producer.get(var)
        if made is None or index.jaxpr.eqns[made].primitive is not jax.lax.reduce_sum_p:
            continue
        summed = index.jaxpr.eqns[made].invars[0]
        if isinstance(summed, jcore.Var):
            rows.update(dict.fromkeys(source for source in _sources(index, summed, REACH)
                                      if aval(source).shape == aval(summed).shape))
    return list(rows)


def _sources(index: fusion.Index, var: jcore.Var, reach: int) -> list[jcore.Var]:
    """`var` and the values it is made from by up to `reach` equations of one operand each (a scale by a
    constant, a cast, a layout), farthest first."""
    chain, current = [var], var
    for _ in range(reach):
        place = index.producer.get(current)
        if place is None:
            break
        operands = list(dict.fromkeys(atom for atom in index.jaxpr.eqns[place].invars
                                      if isinstance(atom, jcore.Var) and not _constant(index, atom)))
        if len(operands) != 1:
            break
        current = operands[0]
        chain.append(current)
    return chain[::-1]


def _attentions(index: fusion.Index, place: int) -> Iterator[Candidate]:
    """Softmax attention's candidates around the exponential at `place` (Dew's
    `scaled_dot_product_attention` over `[B, S, H, D]`): its query and keys the logits product's operands or
    the values they are made from by up to two equations (a scale, a cast), its values the weights' product's
    other operand or its source, its result that product's output or a value made of it by up to three (a
    layout, a cast); a value the region reads beside them a bias where it is floating and a mask where it is
    boolean, a mask of constants alone folded into the region (`normal_form.canonical`); each scalar constant
    it divides or multiplies by a softcap, or none, each constant the region selects in place of masked logits
    its fill, or the call's own, each band its causal mask keeps a sliding window (`_selections`), the call
    causal or not, its softmax in float32 or in its operands' dtype, and its scale on the query before the
    product (Flax's) or on the float32 logits after it (jax.nn's), each tried. Its declaration is the call's
    portable path, on its reference path (`implementation='reference'`), its products as its kernels compute
    them."""
    if not _scalar_anchor(index, place):
        return
    anchor = index.jaxpr.eqns[place].outvars[0]
    logits = _nearest_product(index, _backward(index, anchor), upstream=True)
    if logits is None:
        return
    reached = _forward(index, anchor)
    weighed = _nearest_product(index, reached, upstream=False)
    if weighed is None:
        return
    query, key = index.jaxpr.eqns[logits].invars
    values = next((atom for atom in index.jaxpr.eqns[weighed].invars if atom not in reached), None)
    if not (isinstance(query, jcore.Var) and isinstance(key, jcore.Var) and isinstance(values, jcore.Var)):
        return
    sources = [_sources(index, query, 2), _sources(index, key, 2), _sources(index, values, 2)]
    made = index.jaxpr.eqns[weighed].outvars[0]
    farthest_first = sorted(((distance, var) for var, distance in _forward(index, made, 3).items()),
                            key=lambda pair: -pair[0])
    for q, k, v in itertools.product(*sources):
        if not _attended(q, k, v):
            continue
        for _, output in farthest_first:
            if aval(output).shape != (*aval(q).shape[:-1], aval(v).shape[-1]):
                continue
            extras = _extras(index, (q, k, v), output, most=1)
            if extras is None:
                continue
            logits_shape = (aval(q).shape[0], aval(q).shape[2], aval(q).shape[1], aval(k).shape[1])
            # A mask or bias beside them reads the logits as the call does, broadcast to their shape.
            if extras and not _broadcasts_to(aval(extras[0]).shape, logits_shape):
                continue
            biases = [var for var in _addends(index, logits, anchor) if aval(var).shape == logits_shape]
            for extra in ([extras[0]] if extras else [None, *biases]):
                given = () if extra is None else (extra,)
                region = _between(index, (q, k, v, *given), (output,)) or ()
                fills, windows = _selections(index, (q, k, v, *given), region, output)
                # Under a sequence axis the call takes no fill: its exchanges weigh a masked key nothing. The
                # axis read under the operands' own mesh, which its candidates are traced under (`meshed`).
                with meshed((q, k, v, *given)):
                    shards = sequence_shards()
                fills = fills if shards == 1 else []
                scales = _scalars(index, region, (jax.lax.div_p, jax.lax.mul_p))
                yield from _attention_candidates(q, k, v, output, extra, [None, *scales], [None, *fills],
                                                 [None, *windows])


def _attended(q: jcore.Var, k: jcore.Var, v: jcore.Var) -> bool:
    """Whether Dew's attention takes `q`, `k` and `v` as its query `[B, S, H, D]`, keys `[B, T, K, D]` and
    values `[B, T, K, E]`: of one dtype, one batch, keys and values of one length and head count, which
    divides the queries' heads, and queries and keys of one width. A region over another layout (a model's
    `[B, H, S, D]`) is no call of it: read so, a cross-attention's two query tokens over 127 keys were two
    heads over 127 (`dew.nn.attention_masks.repeat_kv_heads`' refusal). Nor is one read with an operand its
    program cast for the logits beside one it did not (float32 queries over half-precision values): the
    call's float32 softmax is its own option over operands of one dtype (`_attention_candidates`' `wide`),
    which the operands before their casts are tried under."""
    if aval(q).ndim != 4 or aval(k).ndim != 4 or aval(v).ndim != 4:
        return False
    if not aval(q).dtype == aval(k).dtype == aval(v).dtype:
        return False
    (batch, _, heads, width), (_, length, shared, keyed), (_, valued, held, _) = (
        aval(q).shape, aval(k).shape, aval(v).shape)
    return (batch == aval(k).shape[0] == aval(v).shape[0] and length == valued and shared == held
            and width == keyed and shared > 0 and heads % shared == 0)


def _broadcasts_to(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    """Whether `shape` broadcasts to `target` itself: no more dimensions, each 1 or `target`'s from the right
    (a mask `[4, 1, 64, 64]` beside logits `[1, 1, 64, 256]` does not)."""
    return len(shape) <= len(target) and all(
        size in (1, wanted) for size, wanted in zip(reversed(shape), reversed(target), strict=False))


def _addends(index: fusion.Index, logits: int, anchor: jcore.Var) -> list[jcore.Var]:
    """The values added to the logits between their product (at `logits`) and the exponential's
    `anchor`, each made without the product: a bias a program computes from its own inputs, the queries
    among them, which `_extras` reads as the region's own arithmetic and not an operand beside it."""
    product = index.jaxpr.eqns[logits].outvars[0]
    downstream = _forward(index, product, 2 * REACH)
    upstream = _backward(index, anchor, 2 * REACH)
    found: dict[jcore.Var, None] = {}
    for var in upstream:
        place = index.producer.get(var)
        if var not in downstream or place is None or index.jaxpr.eqns[place].primitive is not jax.lax.add_p:
            continue
        for atom in index.jaxpr.eqns[place].invars:
            if isinstance(atom, jcore.Var) and atom not in downstream:
                # The addend as the call takes it, `[B, H, Q, K]`: it or a value it is laid out from (a
                # grouped layout's reshape, a cast).
                found.update(dict.fromkeys(var for var in _sources(index, atom, REACH)
                                           if aval(var).ndim == 4))
    return list(found)


def _nearest_product(index: fusion.Index, reached: dict[jcore.Var, int], *, upstream: bool) -> int | None:
    """The place of the `dot_general` nearest the anchor among the values `reached` (made from them where
    `upstream`, reading them otherwise), None where there is none."""
    places = []
    for var, distance in reached.items():
        made = index.producer.get(var)
        near = ([made] if made is not None else []) if upstream else index.readers[var]
        places += [(distance, place) for place in near
                   if index.jaxpr.eqns[place].primitive is jax.lax.dot_general_p]
    return min(places)[1] if places else None


def _attention_candidates(q: jcore.Var, k: jcore.Var, v: jcore.Var, output: jcore.Var,
                          extra: jcore.Var | None, softcaps, fills, windows) -> Iterator[Candidate]:
    """`_attentions`' candidates over one query, keys, values and result (the module's account)."""
    from dew.nn.attention import AttentionImpl, scaled_dot_product_attention
    from dew.nn.attention_masks import reaching_rows

    dtype = aval(output).dtype
    boolean = extra is not None and aval(extra).dtype == jnp.bool_
    # Whether a causal window passes every key of a row: its last query past the rows that reach one
    # (`attention_masks.reaching_rows`, a number: a recognition runs within a trace), once a window.
    queries, keys = aval(q).shape[-3], aval(k).shape[-3]
    hidden = {window: window is not None and queries > reaching_rows(keys, window) for window in windows}
    choices = itertools.product((False, True), softcaps, (True, False), (True, False), fills, windows)
    for causal, softcap, wide, after, fill, window in choices:
        if window is not None and not causal:
            continue

        def attend(query, key, value, *given, causal=causal, softcap=softcap, wide=wide, after=after,
                   fill=fill, window=window, implementation: AttentionImpl = 'auto'):
            extra_ = given[0] if given else None
            return scaled_dot_product_attention(
                query, key, value, implementation=implementation, causal=causal, softcap=softcap,
                sliding_window=window, force_fp32_for_softmax=wide, scale_logits=after, mask_fill=fill,
                mask=extra_ if boolean else None, bias=None if boolean else extra_).astype(dtype)

        operands = (q, k, v, *([extra] if extra is not None else []))
        options = (causal, softcap, wide, after, fill, window, boolean, dtype)
        # The declaration the proof compares is the reference path's: a call is taken where its kernel reads
        # each row as that does (`_attention_taken`), a row of no mass NaN whatever kernel then takes it.
        # A row's hidden keys count where it can have no mass: a mask hides it wholly, a window passes every
        # key a later row's than the keys hold, or a bias puts -inf on every key a causal or windowed row
        # sees (a finite floor weighing the hidden keys there, where the reference excludes the row). An
        # unbiased causal walk hides no row wholly (each row's reach holds the first key), nor a window that
        # keeps every row within reach of the keys' last, however many queries it has (the reach
        # `attention_masks.reaching_rows` states of every call: 129 queries over 128 keys at width 16, the
        # last row sees keys 113-127), each key it sees a finite logit, as an unmasked call's are
        # (`keeps_reference_rows`' contract: a product overflowing to -inf is no row of no mass any kernel
        # answers for). A fill reaches a row only where one can have no mass. Plain programs' attention
        # holds no sinks.
        biased = extra is not None and not boolean
        masked = boolean or hidden[window] or (biased and (causal or window is not None))
        rows = {"masked": masked, "filled": fill is not None and (masked or biased), "sunk": False,
                "biased": biased}
        yield Candidate(operands, (output,), attend, functools.partial(attend, implementation='reference'),
                        functools.partial(_attention_taken, attend, operands, options, rows))


def _selections(index: fusion.Index, operands: Sequence[jcore.Var], places: Sequence[int],
                output: jcore.Var) -> tuple[list[float], list[int]]:
    """What the region at `places` selects, in its normal form (`normal_form.canonical`: nested programs
    inlined, constants computed): each constant of one value throughout it selects in place of masked
    values (a mask's fill: -inf, a finite large negative), and each window a constant causal band mask keeps
    (a key within `w` positions at or before its query, `w` short of the keys' count: a sliding window),
    each once."""
    if not places:
        return [], []
    read = (atom for place in places for atom in index.jaxpr.eqns[place].invars
            if isinstance(atom, jcore.Var) and atom not in index.consts
            and index.producer.get(atom) not in places)
    inputs = list(dict.fromkeys([*operands, *read]))
    run, consts = _window(index, places, inputs, [output])
    with meshed(inputs):
        closed = normal_form.canonical(jax.make_jaxpr(lambda *values: run(*consts, *values))(
            *(typed(var) for var in inputs)))
    fills: dict[float, None] = {}
    windows: dict[int, None] = {}
    for equation in closed.jaxpr.eqns:
        if equation.primitive is not jax.lax.select_n_p:
            continue
        for atom in equation.invars:
            # A mask is boolean and a fill a float: a typed key's literal (a key's selection) is neither.
            if not isinstance(atom, jcore.Literal) or terms.typed_key(atom.val):
                continue
            held = np.asarray(atom.val)
            if held.dtype == np.bool_ and held.ndim >= 2:
                width = _band(held)
                if width is not None:
                    windows[width] = None
            elif held.size and jnp.issubdtype(held.dtype, jnp.floating):
                # A fill is one value held everywhere, bit for bit (`terms.compact`: read once, never whole).
                compacted = terms.compact(held)
                # A NaN is no fill: an attention's fill is a value, compared as one (`dew.nn.attention`).
                if compacted.size == 1 and not np.isnan(compacted.flat[0]):
                    fills[float(compacted.flat[0])] = None
    return list(fills), list(windows)


def _band(mask: np.ndarray) -> int | None:
    """The width `w` of a causal band `mask` keeps over its last two axes (query, key), the same for every
    leading index: key `j` kept for query `i` exactly where `0 <= i - j < w`; None where it keeps another
    pattern, or every key at or before its query (plain causality)."""
    queries, keys = mask.shape[-2:]
    # One plane for every leading index, or no band (`terms.compact`: the mask the same along each leading
    # axis), so the band's distances read one plane, never a batch's and heads' copies (a 2048-token causal
    # mask over a step's heads, 0.73 s a call, row 6799).
    if terms.compact(mask).shape[:-2] != (1,) * (mask.ndim - 2):
        return None
    plane = mask[(0,) * (mask.ndim - 2)]
    distance = np.arange(queries)[:, None] - np.arange(keys)[None, :]
    # The one width a band of these entries can have, one past the farthest key any query keeps, held to
    # the plane once (each width from 1 compared with it cost a square mask its keys' count again).
    width = int(np.max(np.where(plane, distance, 0), initial=0)) + 1
    if not 1 <= width < keys:
        return None
    return width if np.array_equal((distance >= 0) & (distance < width), plane) else None


KEPT = frozenset({"xla", "reference"})
"""The attention routes that are no kernel of Dew's."""

def _attention_taken(attend: Callable, operands: Sequence[jcore.Var], options: Hashable,
                     rows: Mapping[str, bool]) -> bool:
    """Whether Dew's selector gives the call a kernel of its own (the template, FlashAttention, cuDNN; none
    of `KEPT`) that reads each row as the program's softmax does, the call's reference path
    (`attention_kernels.keeps_reference_rows` of the call's `rows`: whether it hides keys, fills a wholly
    hidden row, or adds a bias; a row of no mass NaN, row 14116), asked once by what it reads (`_TAKEN`): its
    operands' shapes and dtypes, the call's `options` and the context its kernels are chosen in
    (`fusion.choice_context`), each operand's type its placement too, under which its call is traced
    (`meshed`)."""
    key = (tuple(typed(var) for var in operands), options, fusion.choice_context())
    return _cache.holding(_TAKEN, key, lambda: _traced_taken(attend, operands, rows), fusion.DECISIONS_HELD)


_TAKEN: collections.OrderedDict[Hashable, Held[bool]] = collections.OrderedDict()
"""Whether an attention call takes a kernel (`_attention_taken`), with the facts its trace read
(`_cache.holding`: the device's memory, FlashAttention's lowering), the latest
`fusion.DECISIONS_HELD` held:
each shape and option asked of the selector once, however many regions and programs offer it (a Dory step's
recognition traced the call 832 times for 113 regions, 37 of its 46 s, row 6799)."""


def _traced_taken(attend: Callable, operands: Sequence[jcore.Var], rows: Mapping[str, bool]) -> bool:
    """`_attention_taken`'s answer: the call traced over its operands' shapes, its attention route read
    (`generation.routes`), a kernel of Dew's that keeps the reference's rows; not where a kernel a call names
    refuses it (`KernelRefused`); where this host cannot lower the GPU's kernel (`Unlowerable`), as the GPU
    takes it."""
    from dew.nn.attention_kernels import keeps_reference_rows, reverse_only
    from dew.nn.kernels.selection import KernelRefused, Unlowerable

    # A kernel that defines its reverse-mode derivative alone takes the call only where no forward-mode
    # derivative is taken past the rewritten program, or Dew's call supplies it
    # (`fusion.LOWERED_AS_REWRITTEN`).
    differentiable = fusion.LOWERED_AS_REWRITTEN.get() or _cache.FORWARD_MODE_ATTENTION.value

    def keeps(kernel: str) -> bool:
        return keeps_reference_rows(kernel, **rows) and (differentiable or not reverse_only(kernel))

    with generation.routes(alone=True) as found:
        try:
            with meshed(operands):
                jax.eval_shape(attend, *(typed(var) for var in operands))
        except KernelRefused:
            # A kernel a call names that does not take the call: the program's own math runs it.
            return False
        except Unlowerable as unlowered:
            # A kernel the GPU runs and this host cannot lower: the GPU's selector takes it, so a region its
            # proof finds equal is the GPU's call, whose writing refuses the compile here (row 4616); one that
            # reads a row otherwise the GPU does not take, the program as written there and here alike.
            return keeps(unlowered.kernel)
    return any(route.choice == Choice.ATTENTION and route.kernel not in KEPT and keeps(route.kernel)
               for route in found)


_QUERY_PASSTHROUGH = frozenset({
    jax.lax.broadcast_in_dim_p, jax.lax.convert_element_type_p, jax.lax.reshape_p,
    jax.lax.transpose_p, jax.lax.squeeze_p, jax.lax.slice_p, jax.lax.concatenate_p,
})

_STATE_PASSTHROUGH = frozenset({
    jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.transpose_p,
    jax.lax.squeeze_p, jax.lax.slice_p, jax.lax.dynamic_slice_p, jax.lax.stop_gradient_p,
})


def _state_source_dtype(index: fusion.Index, var: jcore.Var):
    """Narrowest floating source dtype losslessly widened into `var` through pure view/copy ops."""
    current = aval(var).dtype
    cur: jcore.Var = var
    seen: set[jcore.Var] = set()
    while cur not in seen:
        seen.add(cur)
        place = index.producer.get(cur)
        if place is None:
            break
        eq_ = index.jaxpr.eqns[place]
        if not eq_.invars:
            break
        src = eq_.invars[0]
        if not isinstance(src.aval, ShapedArray):
            break
        if eq_.primitive in _STATE_PASSTHROUGH:
            if not isinstance(src, jcore.Var):
                break
            cur = src
        elif (eq_.primitive is jax.lax.convert_element_type_p
              and terms.dtype_lossless_in(src.aval.dtype, current)):
            current = src.aval.dtype
            if not isinstance(src, jcore.Var):
                break
            cur = src
        else:
            break
    return current


def _nonpositive_decay(bound: terms.Magnitude | None, proved: terms.Apart) -> bool:
    """Whether a decay operand is statically proven nonpositive (`<= 0`, no NaN)."""
    return proved.number and (proved.sign < 0 or bound == terms.NOTHING)


_KernelLayout = tuple[jnp.dtype, int, int, int]
"""`(inter_dtype, inter_nmant, stored_sub_exp, chunk_size)` of a dispatched recurrence kernel."""

_RECURRENCE_ROUTES: collections.OrderedDict[
    Hashable, Held[tuple[bool, frozenset[str], _KernelLayout | None]]] = collections.OrderedDict()
"""Selected forward/training recurrence kernels and captured Mosaic layout by `(kind, typed operands, opts,
ctx)` (`_recurrence_kernels`)."""


def _operand_precision(operand) -> tuple[jnp.dtype, int, int]:
    """`(inter_dtype, inter_nmant, stored_sub_exp)` represented by a recurrence `mainloop.Operand`: 1-part
    fp32 is TF32 (10 mantissa bits); 1-part 16-bit is its native mantissa; multi-part splits hold
    `parts * (stored.nmant + 1) - 1` mantissa bits down to `stored`'s subnormal floor."""
    dt = jnp.dtype(operand.dtype)
    stored_info = jnp.finfo(operand.stored)
    sub_exp = int(stored_info.minexp) - int(stored_info.nmant)
    if operand.parts == 1:
        return dt, (10 if dt == jnp.float32 else int(jnp.finfo(dt).nmant)), sub_exp
    part_bits = int(stored_info.nmant) + 1
    return dt, min(int(jnp.finfo(dt).nmant), operand.parts * part_bits - 1), sub_exp


def _fla_layout(common) -> _KernelLayout:
    """`(inter_dtype, inter_nmant, stored_sub_exp, chunk_size)` for the `fla` recurrence kernel."""
    from dew.nn.kernels import recurrence

    common_dt = jnp.dtype(common)
    limits = jnp.finfo(common_dt)
    nmant = 10 if common_dt == jnp.float32 else int(limits.nmant)
    return common_dt, nmant, int(limits.minexp) - int(limits.nmant), recurrence.CHUNK_SIZE


def _lossless_in_layout(src_dtype, inter_dtype, inter_nmant: int, stored_sub_exp: int) -> bool:
    """Whether every finite value of `src_dtype` is exact in a kernel layout `(inter_dtype, inter_nmant,
    stored_sub_exp)`."""
    if not terms.dtype_lossless_in(src_dtype, inter_dtype):
        return False
    src = jnp.finfo(src_dtype)
    return int(src.nmant) <= inter_nmant and int(src.minexp) - int(src.nmant) >= stored_sub_exp


def _norm_bits(bound: terms.Magnitude, apart: terms.Apart, half_key_bits: int) -> int:
    """Upper log2 bound on the Euclidean norm of a last-axis vector (`terms.NOTHING` for exact zero)."""
    if bound == terms.NOTHING:
        return terms.NOTHING
    return 0 if apart.unit_norm else bound + half_key_bits


def _recurrence_bounded(
    state_bound: terms.Magnitude | None, state_apart: terms.Apart,
    q_bound: terms.Magnitude | None, q_apart: terms.Apart,
    k_bound: terms.Magnitude | None, k_apart: terms.Apart,
    v_bound: terms.Magnitude | None, v_apart: terms.Apart,
    beta_bound: terms.Magnitude | None, beta_apart: terms.Apart, *,
    seq_len: int, key_width: int, inter_dtype, inter_nmant: int, stored_sub_exp: int, chunk_size: int,
    state_dtype, state_source_dtype, out_dtype, scale: float | None, delta: bool, has_beta: bool,
    decay: str,
) -> bool:
    """Whether the selected chunked kernel's captured operand layout (`_recurrence_kernels`) preserves
    lossless entering-state and inter-chunk carries, upper-range finiteness (ungated `K @ K^T`, `Q @ K^T`,
    contractive WY inverse, peak state/readout), and lower-range non-underflow into `out_dtype` (row 3450)."""
    if (state_bound is None or q_bound is None or k_bound is None or v_bound is None
            or not (state_apart.finite and q_apart.finite and k_apart.finite and v_apart.finite)
            or (scale is not None and (not math.isfinite(scale) or scale <= 0.0 or scale > 1.0))
            or (has_beta and (beta_bound is None or not beta_apart.finite))):
        return False
    inter_info, out_info = jnp.finfo(inter_dtype), jnp.finfo(out_dtype)
    if inter_nmant < int(out_info.nmant):
        return False
    if state_bound != terms.NOTHING and not _lossless_in_layout(
            state_source_dtype, inter_dtype, inter_nmant, stored_sub_exp):
        return False
    work_cap = min(56, int(inter_info.maxexp) - 4)
    v_cap = int(out_info.minexp) - int(inter_info.minexp)
    key_bits = math.ceil(math.log2(max(key_width, 1)))
    half_key_bits = (key_bits + 1) // 2
    seq_bits = math.ceil(math.log2(max(seq_len, 1)))
    beta_bits = 0 if not has_beta else (beta_bound or 0)
    beta_lift = max(0, beta_bits) if (has_beta and beta_bound != terms.NOTHING) else 0
    v_elem = terms.NOTHING if v_bound == terms.NOTHING else (0 if v_apart.unit_norm else v_bound)
    h0_norm = terms.NOTHING if state_bound == terms.NOTHING else state_bound + half_key_bits
    k_norm = _norm_bits(k_bound, k_apart, half_key_bits)
    q_norm = _norm_bits(q_bound, q_apart, half_key_bits)
    # Ungated `K @ K^T` and `Q @ K^T` stay finite even at zero `beta`/`Q`; operands stay within `v_cap`.
    # Allow 1 bit on `v_elem + beta_lift` for `terms._bounded`'s `UNIT + 1` headroom on `sigmoid(beta)`.
    if ((v_elem != terms.NOTHING and v_elem + beta_lift > v_cap + 1)
            or (h0_norm != terms.NOTHING and h0_norm > v_cap)
            or (k_norm != terms.NOTHING and (2 * k_norm > work_cap or k_norm > max(0, v_cap)))
            or (q_norm != terms.NOTHING and (
                q_norm > max(0, v_cap) or (k_norm != terms.NOTHING and q_norm + k_norm > work_cap)))):
        return False
    if delta:
        k_norm_sq = 0 if k_apart.unit_norm else (2 * k_bound + key_bits)
        if (not (beta_apart.number and (beta_apart.sign > 0 or beta_bound == terms.NOTHING))
                or (k_bound != terms.NOTHING and beta_bound is not None and beta_bound != terms.NOTHING
                    and beta_bound + k_norm_sq > terms.UNIT + 1)):
            return False
    write_bits = (terms.NOTHING if v_bound == terms.NOTHING or k_norm == terms.NOTHING
                  or (has_beta and beta_bound == terms.NOTHING)
                  else v_bound + k_norm + beta_bits + seq_bits)
    state_unchanged = write_bits == terms.NOTHING and (
        state_bound == terms.NOTHING
        or (decay == "none" and (not delta or k_norm == terms.NOTHING
                                 or (has_beta and beta_bound == terms.NOTHING))))
    if seq_len > chunk_size and not state_unchanged and not _lossless_in_layout(
            state_dtype, inter_dtype, inter_nmant, stored_sub_exp):
        return False
    state_peak = (write_bits if h0_norm == terms.NOTHING
                  else h0_norm if write_bits == terms.NOTHING
                  else max(h0_norm, write_bits) + 1)
    return (state_peak == terms.NOTHING
            or (state_peak + 2 <= work_cap
                and (q_norm == terms.NOTHING or q_norm + state_peak + 2 <= work_cap)
                and (k_norm == terms.NOTHING or k_norm + state_peak + 2 <= work_cap)))


def _positive_scalar(atom) -> float | None:
    """Positive finite floating scalar literal (`!= 1.0`), or None."""
    if (not isinstance(atom, jcore.Literal) or terms.typed_key(atom.val)
            or isinstance(atom.val, (jax.Array, jax_core.Tracer))):
        return None
    scalar = np.asarray(atom.val)
    if scalar.ndim != 0 or not jnp.issubdtype(scalar.dtype, jnp.floating):
        return None
    factor = float(scalar)
    return factor if factor > 0.0 and np.isfinite(factor) and factor != 1.0 else None


def _query_scales(inner: jcore.Jaxpr, q_var: jcore.Var, key_width: int) -> tuple[float | None, ...]:
    """Candidate query scales extracted solely along `q_var`'s forward dataflow in `inner`, beside `None`
    and `key_width ** -0.5`."""
    found: dict[float | None, None] = {None: None}
    if key_width > 1:
        found[key_width ** -0.5] = None

    def walk(jaxpr: jcore.Jaxpr, active: set[jcore.Var]) -> None:
        for equation in jaxpr.eqns:
            if not any(isinstance(atom, jcore.Var) and atom in active for atom in equation.invars):
                continue
            if equation.primitive in _QUERY_PASSTHROUGH:
                active.update(equation.outvars)
                continue
            body = purely_called(equation)
            if body is not None:
                sub_active = {inner_in for outer_in, inner_in in zip(equation.invars, body.invars,
                                                                     strict=True)
                              if isinstance(outer_in, jcore.Var) and outer_in in active}
                walk(body, sub_active)
                if any(isinstance(out, jcore.Var) and out in sub_active for out in body.outvars):
                    active.update(equation.outvars)
                continue
            if equation.primitive in (jax.lax.mul_p, jax.lax.div_p) and len(equation.invars) == 2:
                left, right = equation.invars
                left_q = isinstance(left, jcore.Var) and left in active
                right_q = isinstance(right, jcore.Var) and right in active
                if left_q and not right_q and (factor := _positive_scalar(right)) is not None:
                    scale = factor if equation.primitive is jax.lax.mul_p else 1.0 / factor
                    if scale > 0.0 and math.isfinite(scale) and scale != 1.0:
                        found[scale] = None
                    active.update(equation.outvars)
                elif (right_q and not left_q and equation.primitive is jax.lax.mul_p
                      and (factor := _positive_scalar(left)) is not None):
                    found[factor] = None
                    active.update(equation.outvars)

    walk(inner, {q_var})
    return tuple(found)


def _recurrence_step_declared(*values, hooks, roles: tuple[tuple[str, int], ...], out_dtype):
    """Token-step reference matching a `scan_p` body's `(next_state, out_t)` signature."""
    from dew.nn.kernels import recurrence

    by_name = {name: values[pos] for name, pos in roles}
    step = recurrence.Step(
        state=values[0], query=by_name["query"], key=by_name["key"], value=by_name["value"],
        log_decay=by_name.get("log_decay"), beta=by_name.get("beta"))
    out, _, held = recurrence.step_reference(hooks, step, dtype=out_dtype)
    return held, out


def _recurrence_chunk_call(*values, hooks, roles: tuple[tuple[str, int], ...], out_dtype):
    """Chunked recurrence lowering replacing a recognized `[S, B, ...]` `scan_p` equation. Nonpositive
    decays below `RESET_DECAY` (such as `-inf` hard resets) clamp to `RESET_DECAY` so prefix sums stay
    finite on every route (`mosaic_gpu`, `fla`, `xla`) while keeping `NaN` untouched."""
    from dew.algebra.scan import RESET_DECAY
    from dew.nn.kernels import recurrence_chunk

    by_name = {name: jnp.swapaxes(values[pos], 0, 1) for name, pos in roles}
    log_decay = by_name.get("log_decay")
    if log_decay is not None:
        floor = jnp.asarray(RESET_DECAY, log_decay.dtype)
        log_decay = jnp.where(log_decay < floor, floor, log_decay)
    chunk = recurrence_chunk.Chunk(
        state=values[0], query=by_name["query"], key=by_name["key"], value=by_name["value"],
        log_decay=log_decay, beta=by_name.get("beta"))
    out, final = recurrence_chunk.chunk(hooks, chunk, dtype=out_dtype)
    return final, jnp.swapaxes(out, 0, 1)


def _recurrence_kernels(call: Callable, operands: Sequence[jcore.Var], options: Hashable, *,
                        vjp: bool) -> tuple[bool, frozenset[str], _KernelLayout | None]:
    """`(admitted, kernels, mosaic_layout)` for `call` in forward (`vjp=False`, admitted only when a
    non-portable kernel takes it) or training (`vjp=True`, admitted whenever VJP succeeds without
    `KernelRefused`), capturing the dispatched Mosaic `Call.held` and `Call.chunk` directly from the same
    forward or `launch_report.pulled()` training probe via `chunk_forward.observed()`."""
    # Asked once by the types its probes trace at, each operand's placement and manual variance among them
    # (`forms.typed`), as `_attention_taken` asks: a scan's replicated and varying operands probe apart.
    shapes = tuple(typed(var) for var in operands)
    key = ("recurrence_vjp" if vjp else "recurrence_fwd", shapes, options, fusion.choice_context())

    def probe() -> tuple[bool, frozenset[str], _KernelLayout | None]:
        from dew.nn.kernels.selection import KernelRefused
        from dew.nn.kernels.templates.recurrence import chunk_forward

        def trained(*values):
            # The forward and its reverse traced once: the pullback of the outputs' zeros, routed by their
            # types as any cotangent's.
            out, pull = jax.vjp(call, *values)
            return pull(jax.tree.map(jnp.zeros_like, out))

        with generation.routes(alone=True) as found, chunk_forward.observed() as calls:
            try:
                jax.eval_shape(trained if vjp else call, *shapes)
            except KernelRefused:
                # A kernel named or selected that refuses this call leaves the plain scan intact.
                return False, frozenset(), None
            kernels = frozenset(route.kernel for route in found
                                if route.choice in (Choice.GATED_DELTA_RULE, Choice.SSD)
                                and route.kernel not in KEPT)
            mosaic = (*_operand_precision(calls[-1].held), int(calls[-1].chunk)) if calls else None
            return (vjp or bool(kernels)), kernels, mosaic

    return _cache.holding(_RECURRENCE_ROUTES, key, probe, fusion.DECISIONS_HELD)


def _recurrence_route_admits(
    call: Callable, operands: Sequence[jcore.Var], options: Hashable, hooks, *,
    state_bound: terms.Magnitude | None, state_apart: terms.Apart, state_source_dtype,
    q_bound: terms.Magnitude | None, q_apart: terms.Apart,
    k_bound: terms.Magnitude | None, k_apart: terms.Apart,
    v_bound: terms.Magnitude | None, v_apart: terms.Apart,
    beta_bound: terms.Magnitude | None, beta_apart: terms.Apart,
    seq_len: int, key_width: int, common, out_dtype, scale: float | None, delta: bool, has_beta: bool,
) -> bool:
    """Validate training VJP eligibility and numerical range against each ACTUAL selected forward and
    training kernel's captured operand layout (`_recurrence_kernels`), checked only after token equivalence
    is proven. Under `forms="accurate"` (`docs/design/algebra.md §3`, `docs/design/testing.md`) leaves plain
    token scans intact so exact fp32 intra-chunk cancellation is preserved; under default `forms="fast"`
    admits `bf16` delta-rule scans under the default-form contract (Check-1 on drawn inputs, finite where
    the reference is finite, and exact zero for structural zeros—zero/empty operands—per
    `docs/design/testing.md` and Check-1's term-sized cancelling-row rule, not accidental cancellation of
    nonzero `bf16` scores) while holding entering-state, chunk-boundary, WY-inverse, and overflow/subnormal
    guards."""
    if generation.numerics().forms == "accurate":
        return False
    fwd_ok, fwd_kernels, fwd_mosaic = _recurrence_kernels(call, operands, options, vjp=False)
    bwd_ok, bwd_kernels, bwd_mosaic = _recurrence_kernels(call, operands, options, vjp=True)
    if not (fwd_ok and bwd_ok):
        return False
    active = [*((kernel, fwd_mosaic) for kernel in fwd_kernels),
              *((kernel, bwd_mosaic) for kernel in bwd_kernels)]
    if not active:
        return False
    state_dtype = aval(operands[0]).dtype
    for kernel, captured in active:
        layout = captured if kernel == "mosaic_gpu" else (_fla_layout(common) if kernel == "fla" else None)
        if layout is None or not _recurrence_bounded(
                state_bound, state_apart, q_bound, q_apart, k_bound, k_apart, v_bound, v_apart,
                beta_bound, beta_apart, seq_len=seq_len, key_width=key_width,
                inter_dtype=layout[0], inter_nmant=layout[1], stored_sub_exp=layout[2], chunk_size=layout[3],
                state_dtype=state_dtype, state_source_dtype=state_source_dtype, out_dtype=out_dtype,
                scale=scale, delta=delta, has_beta=has_beta, decay=hooks.decay):
            return False
    return True


def _recurrence_candidates(
    scan_body: jcore.Jaxpr, operands: tuple[jcore.Var, ...], outputs: tuple[jcore.Var, ...],
    xs_avals: tuple, state_aval, ys_aval, q_cands: Sequence[int], g_cands: Sequence[int | None],
    held: Mapping[jcore.Var, terms.Magnitude | None], apart: Mapping[jcore.Var, terms.Apart],
    state_source_dtype,
) -> Iterator[Candidate]:
    """Yield `recurrence.Hooks` candidates for validated `(query, log_decay, beta, key, value)` splits."""
    from dew.nn.kernels import recurrence
    from dew.nn.precision import at_least_fp32

    _, value_heads, key_width, value_width = state_aval.shape
    seq_len = ys_aval.shape[0]
    state_bound, state_apart = held.get(operands[0]), apart.get(operands[0], terms.NOWHERE)
    operand_facts = tuple((held.get(var), apart.get(var, terms.NOWHERE)) for var in operands)
    xs = operands[1:]
    body_xs = scan_body.jaxpr.invars[1:]
    for q_idx in q_cands:
        q_heads = xs_avals[q_idx].shape[2]
        q_bound, q_apart = held.get(xs[q_idx]), apart.get(xs[q_idx], terms.NOWHERE)
        scales = _query_scales(scan_body.jaxpr, body_xs[q_idx], key_width)
        for g_idx in g_cands:
            if g_idx == q_idx:
                continue
            rest = [i for i in range(len(xs_avals)) if i not in (q_idx, g_idx)]
            betas = [i for i in rest if xs_avals[i].ndim == 3 and xs_avals[i].shape[2] == value_heads]
            if len(betas) > 1 or len(rest) - len(betas) != 2:
                continue
            beta_idx = betas[0] if betas else None
            beta_bound = None if beta_idx is None else held.get(xs[beta_idx])
            beta_apart = terms.NOWHERE if beta_idx is None else apart.get(xs[beta_idx], terms.NOWHERE)
            kv_idxs = [i for i in rest if i != beta_idx]
            decay = "none" if g_idx is None else ("scalar" if xs_avals[g_idx].ndim == 3 else "vector")
            modes = ((True, False), (False, True)) if beta_idx is not None else ((False, False),)
            for k_idx, v_idx in ((kv_idxs[0], kv_idxs[1]), (kv_idxs[1], kv_idxs[0])):
                if (xs_avals[k_idx].shape[2:] != (q_heads, key_width)
                        or xs_avals[v_idx].shape[2:] != (value_heads, value_width)):
                    continue
                common = jnp.result_type(xs_avals[q_idx].dtype, xs_avals[k_idx].dtype, xs_avals[v_idx].dtype)
                if at_least_fp32(common) != state_aval.dtype:
                    continue
                k_bound, k_apart = held.get(xs[k_idx]), apart.get(xs[k_idx], terms.NOWHERE)
                v_bound, v_apart = held.get(xs[v_idx]), apart.get(xs[v_idx], terms.NOWHERE)
                roles_list: list[tuple[str, int]] = [("query", q_idx + 1), ("key", k_idx + 1),
                                                     ("value", v_idx + 1)]
                if g_idx is not None:
                    roles_list.append(("log_decay", g_idx + 1))
                if beta_idx is not None:
                    roles_list.append(("beta", beta_idx + 1))
                roles = tuple(roles_list)
                for delta, write_gate in modes:
                    # Both `mosaic_gpu` and `fla` narrow delta-rule `beta` to `common` (q/k/v dtype).
                    if (delta and beta_idx is not None
                            and jnp.result_type(common, xs_avals[beta_idx].dtype) != common):
                        continue
                    for scale in scales:
                        hooks = recurrence.Hooks(decay=decay, scale=scale, delta=delta, write_gate=write_gate)
                        declared = functools.partial(_recurrence_step_declared, hooks=hooks, roles=roles,
                                                     out_dtype=ys_aval.dtype)
                        call = functools.partial(_recurrence_chunk_call, hooks=hooks, roles=roles,
                                                 out_dtype=ys_aval.dtype)
                        opts = (hooks, roles, ys_aval.dtype)
                        admit = functools.partial(
                            _recurrence_route_admits, call, operands, opts, hooks,
                            state_bound=state_bound, state_apart=state_apart,
                            state_source_dtype=state_source_dtype,
                            q_bound=q_bound, q_apart=q_apart, k_bound=k_bound, k_apart=k_apart,
                            v_bound=v_bound, v_apart=v_apart, beta_bound=beta_bound, beta_apart=beta_apart,
                            seq_len=seq_len, key_width=key_width, common=common, out_dtype=ys_aval.dtype,
                            scale=scale, delta=delta, has_beta=beta_idx is not None)
                        yield Candidate(
                            operands, outputs, call, declared,
                            lambda call=call, operands=operands, opts=opts: (
                                _recurrence_kernels(call, operands, opts, vjp=False)[0]),
                            body=scan_body, key=(opts, operand_facts, state_source_dtype),
                            training_ok=admit)


def _recurrences(index: fusion.Index, place: int) -> Iterator[Candidate]:
    """Linear-recurrence candidates anchored on a `scan_p` equation (row 3450): verifies array avals,
    state/output shapes, step-body equation budget (`SPAN`), shared `terms.proven` decay/range proofs, and
    data-dependency roles (`read_by`) before offering `recurrence.Hooks` declarations to the e-graph."""
    equation = index.jaxpr.eqns[place]
    operands = tuple(atom for atom in equation.invars if isinstance(atom, jcore.Var))
    if (equation.primitive is not jax.lax.scan_p or equation.effects
            or equation.params.get("reverse")
            or len(equation.outvars) != 2
            or len(operands) != len(equation.invars)):
        return
    ft_in, ft_out = equation.params.get("ft_in"), equation.params.get("ft_out")
    if ft_in is None or ft_out is None:
        return
    consts_n, carry_n, xs_n = (len(group) for group in ft_in.elts)
    carry_out_n, ys_out_n = (len(group) for group in ft_out.elts)
    length = equation.params["length"]
    if (consts_n != 0 or carry_n != 1 or carry_out_n != 1 or ys_out_n != 1
            or length < 1 or not 3 <= xs_n <= 5):
        return
    scan_body = equation.params["jaxpr"]
    inner = scan_body.jaxpr
    if not all(isinstance(var.aval, ShapedArray)
               for var in (*operands, *equation.outvars, *inner.invars, *inner.outvars)):
        return
    xs = operands[1:]
    state_var, final_var, ys_var = operands[0], equation.outvars[0], equation.outvars[1]
    state_aval, final_aval, ys_aval = aval(state_var), aval(final_var), aval(ys_var)
    if (state_aval.ndim != 4 or final_aval.shape != state_aval.shape or final_aval.dtype != state_aval.dtype
            or any(d <= 0 for d in state_aval.shape)
            or not jnp.issubdtype(state_aval.dtype, jnp.floating) or state_aval.dtype.itemsize < 4):
        return
    batch, value_heads, key_width, value_width = state_aval.shape
    if (ys_aval.shape != (length, batch, value_heads, value_width)
            or not jnp.issubdtype(ys_aval.dtype, jnp.floating)):
        return
    xs_avals = tuple(aval(var) for var in xs)
    if any(a.ndim not in (3, 4) or a.shape[:2] != (length, batch) or not jnp.issubdtype(a.dtype, jnp.floating)
           for a in xs_avals):
        return
    if sum(1 for _ in equations(inner)) > SPAN:
        return
    state_deps = read_by(inner, (inner.outvars[0],))
    out_deps = read_by(inner, (inner.outvars[1],))
    exp_targets = [var for eq_ in inner.eqns if _holds(eq_, jax.lax.exp_p) for var in eq_.outvars]
    exp_deps = read_by(inner, exp_targets) if exp_targets else set()
    body_xs = inner.invars[1:]
    q_cands = [i for i, a in enumerate(xs_avals)
               if a.ndim == 4 and a.shape[2] > 0 and a.shape[3] == key_width and value_heads % a.shape[2] == 0
               and body_xs[i] not in state_deps and body_xs[i] in out_deps]
    if not q_cands:
        return
    held, apart = terms.proven(index.jaxpr, consts=index.consts, targets=operands, deep=True)
    if exp_targets:
        g_cands: list[int | None] = [
            i for i, a in enumerate(xs_avals)
            if body_xs[i] in exp_deps and _nonpositive_decay(held.get(xs[i]), apart.get(xs[i], terms.NOWHERE))
            and ((a.ndim == 3 and a.shape[2] == value_heads)
                 or (a.ndim == 4 and a.shape[2:] == (value_heads, key_width)))
        ]
        if not g_cands:
            return
    else:
        g_cands = [None]
    yield from _recurrence_candidates(
        scan_body, operands, tuple(equation.outvars), xs_avals,
        state_aval, ys_aval, q_cands, g_cands, held, apart, _state_source_dtype(index, state_var))


ATTENTION = (Family(jax.lax.exp_p, _attentions),)
"""Attention, recognized before the products, so a product inside it is none of theirs."""

RECURRENCES = (Family(jax.lax.scan_p, _recurrences),)
"""Linear recurrences (`scan_p` whose step body matches `recurrence.step_reference`), lowered to
`recurrence_chunk.chunk` before products and norms."""

NORMS = (Family(jax.lax.rsqrt_p, _norms), Family(jax.lax.logistic_p, _swiglus))
"""The norms, after the products, so an epilogue's norm is the product's; a gated norm before a SwiGLU, so its
activation is the norm's."""

ANCHORS = frozenset(family.anchor for family in (*ATTENTION, *RECURRENCES, *NORMS))
"""Every family's anchor: a body binding none of them at any depth holds no region `recognized` writes, as
`recognized` asks of its families before it reads the body."""


def binds_any(jaxpr: jcore.Jaxpr, primitives: Collection[jcore.Primitive]) -> bool:
    """Whether `jaxpr` binds one of `primitives` at any depth of the programs it nests (`_bound`, held a
    program)."""
    return not _bound(jaxpr).isdisjoint(primitives)
