"""Template forms derived from a declaration through the e-graph (docs/design/algebra.md §6.9): a reduction's
math stated on whole operands becomes the state a kernel carries along its walked axis, that state's empty
value, one tile's step into it, the merge of two states (a split walk's, the work scheduler's fix-up), the
outputs a finished state gives and the outputs along the walked axis a tile gives alone.

The declaration, traced at one tile, enters the e-graph as terms (`terms.region`). Facts the rules read are
saturated first (`_walking`): each value's walked axis (from each operand's, through the layouts, reductions
and products that move it), which values read no walked reduction (`local`), which reductions sum or take
the maximum along the walked axis (`summed`, `peaked`), which values are functions of walked maxima alone
(`anchor`), and which scale as `exp(-k)` with such a value `k` (`scales`: `exp(x - k)` and what multiplies,
selects or sums it). The derivation's rules (`_decoupled`) then say what a step, a merge, a finish and a
carried state read of each value (`Term.stepped`, `merged`, `finished`, `held`): each distributes over the
language, and at a walked reduction a monoid's identity holds (the maximum of the carried and the tile's; a
sum's carried plus the tile's), a sum that scales with an anchor rescaled by `exp(k_carried - k_new)` first
(Neptune's correction terms: online softmax and its split-walk merge, derived rather than written). A
carried state is `Term.state` (its reduction's index, the side of a merge). The engine's rule sets the
numerics admit (`rules.admitted`) saturate in the same e-graph, and extraction under the program's cost
(`cost.model`) picks each form from both; the derivation's own constructors cost without bound, so a value no
rule rewrites (a sum that reads a maximum otherwise, an output along the walked axis that reads a reduction)
leaves its form unpriced, and the declaration is refused (`Refused`). Dew's products in a declaration
(`float32_einsum`, under a wide arithmetic a choice by platform) enter as their default branch's product and
are evaluated as Dew's (`float32_dot_general`). The decoupling reorders rounding.

The forms are terms, stored and keyed by this module's code (`stored.key`); the functions a template calls
evaluate them where they run (`dew.algebra.walks.derive`), apart from it, so no change to how a form is
evaluated keys a stored entry.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import logging
import math
import numbers
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore

import _rime
from dew import _cache
from dew._cache import ALGEBRA, unintercepted
from dew._facts import Facts, recording, replay
from dew._rime.algebra import ProgramBuilder, shape_sexpr
from dew.algebra import cost, derive_moments, engine, extract, records, rules, stored, terms
from dew.algebra.forms import Refused, inlined
from dew.algebra.terms import Term
from dew.nn.kernels.targets import GpuTarget

Axes = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Reduction:
    """A walk whose state is monoids' (attention): `function(**operands)` on whole operands in plain JAX,
    each operand's axes by name (`operands`), the axis the kernel walks in tiles (`walked`), and the
    exponent's base the template takes (`exponent`: 2 where it folds `log2(e)` into its logits, `"e"`
    otherwise), which the derivation keeps; `ranges` bounds operands' magnitudes by name, the range facts a
    reordering's new intermediates are held under (docs/design/algebra.md §6.3), an operand it names none
    of unbounded."""

    function: Callable
    operands: Mapping[str, Axes]
    walked: str
    exponent: Literal[2, "e"] = "e"
    ranges: Mapping[str, float | tuple[float, float]] = dataclasses.field(default_factory=dict)
    exact: bool = False
    """Whether its forms are extracted exactly (`extract.cheapest`): a declaration whose greedy extraction the
    test suite's oracle finds dearer than the optimum (`dew._cache.Passes.checked`)."""
    exponential: Callable[..., jax.Array] | None = None
    """The implementation of its exponential (`exponent`'s base), `exponential(x, scale=1.0)`, `exp(x scale)`
    in the reals, which its walk's every exponential of that base evaluates by, an exponential of a
    difference times a literal taking the literal as its `scale` (raw logits', `walks._scaled`): a numerics
    choice of the declaration's (attention's accurate form's `natural_exp`, as exact as the reference's on
    every backend), equal to the plain one in the reals; None for JAX's."""
    rescale: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    """The factor a carried state takes from its anchor `carried` to the walk's new one `now`, the walk's
    weights' exponential of their difference: `exp(carried - now)` in the reals, or `exp((carried - now) c)`
    where the weights are `exp((x - b) c)` (raw logits, `c` the declaration's literal, which the rescale
    carries itself: only a declaration that states its rescale walks scaled weights, `WALKING_SCALED`),
    which the walk's rescale evaluates by where given (attention's accurate form's `carried`, its exponent's
    rounding compensated); None for the plain exponential of the difference."""
    quotient: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    """The division its finish evaluates each of its quotients by, `quotient(a, b)`, `b` broadcastable to `a`
    (a row's total, its other axes one, `walks.evaluator`): `a / b` in IEEE arithmetic, bit for bit, wherever
    the declaration's finish divides (attention's: a total of at least one, finite weighted values), a
    numerics choice of the declaration's implementation (a kernel's reciprocal of the row and a corrected
    product, `dew.nn.division.row_quotient`, fewer live registers than a division of each element); None
    for JAX's division. Its walk's steps and merges divide as JAX does."""
    undifferentiated: bool = False
    """Whether nothing differentiates its forms (a template's own walk, whose backward is the template's), so
    its derivation takes the rewrites only such forms may (`rules.UNDIFFERENTIATED`: a positive scale out of
    an extremum, the same bits, whose rounded ties a derivative would share)."""
    lag: float | None = None
    """How far past its carried value a tile's maximum must reach before a walked maximum's step moves it (in
    the walk's exponent's units): the step keeps the carried maximum unless the tile's exceeds it by more than
    `lag`, so most steps rescale nothing (their factor is exactly one) and the weights reach at most
    `exponent ** lag` (FlashAttention-4's rescale threshold); a merge still takes the larger, and the finish,
    a quotient of sums at one anchor, is the same. A walk whose output reads the maximum any other way (the
    maximum itself, its log-sum) is refused (`_lag_cancels`). None steps to every tile's maximum."""

    @property
    def walked_axes(self) -> dict[str, int]:
        return {name: axes.index(self.walked) for name, axes in self.operands.items() if self.walked in axes}

    @property
    def indexed_ranges(self) -> dict:
        return {index: self.ranges[name] for index, name in enumerate(self.operands) if name in self.ranges}


_log = logging.getLogger(__name__)

EXPONENTIALS = {"e": "exp", 2: "exp2"}
"""The language's exponential of each base a declaration states (`Reduction.exponent`): the exponentials a
walk's weights scale by, whose parameters a declaration's own rescale reads."""


class _DerivationPlan(NamedTuple):
    """Rust ruleset selection for one walk derivation (`rime_algebra::derive_rules`)."""

    walking_id: str
    decoupled_id: str
    decoupled_name: str
    rescaled: bool
    moments: bool


def _schedule_for(region: terms.Region, *, rescaled: bool) -> _DerivationPlan:
    """Select base or moment-extended Rust derivation rulesets once from `derive_moments.may_have_moments`."""
    moments = derive_moments.may_have_moments(region)
    return _DerivationPlan(
        walking_id="rs_walking_scaled" if rescaled else "rs_walking",
        decoupled_id="rs_decoupled_rescaled" if rescaled else "rs_decoupled",
        decoupled_name="decoupled rescaled" if rescaled else "decoupled",
        rescaled=rescaled,
        moments=moments,
    )


_REDUCE = terms.ref(Term.reduce)
_DOT = terms.ref(Term.dot)
_READINGS = frozenset(map(terms.ref, (Term.stepped, Term.merged, Term.finished, Term.held)))
"""The derivation's readings by constructor (`terms.made_by`): a form that keeps one is no form."""


def _walked_reductions(session, builder: ProgramBuilder, region: terms.Region) -> tuple[Term, ...]:
    """Walked `sum`/`max` reductions and walked-contracting products in `region`, in program order."""
    found = []
    seen: set[Hashable] = set()
    for term, _ in region.shapes:
        made = terms.made_by(term)
        if made == _DOT:
            named = terms.key(term)
            if named not in seen and (h := builder.handle_of(term)) is not None and session.check(f"(summed {h})"):
                seen.add(named)
                found.append(term)
        elif made == _REDUCE:
            named = terms.key(term)
            if named in seen:
                continue
            args = terms.args_of(term, Term.reduce)
            monoid = None if args is None else terms.text(args[1])
            h = builder.handle_of(term)
            if h is not None and ((monoid == "sum" and session.check(f"(summed {h})"))
                                  or (monoid == "max" and session.check(f"(peaked {h})"))):
                seen.add(named)
                found.append(term)
    return tuple(found)


@dataclasses.dataclass(frozen=True)
class _Forms:
    """A declaration's derived forms at one tile: its region, its walked reductions in order, each one's step
    and merge, each output's finish (None for one along the walked axis) and whether it is mapped (a tile's
    alone), the leaves' values given (the tile's operands), the region's leaves the walked operands occupy,
    and the report of the rewrite that chose the forms."""

    region: terms.Region
    reductions: tuple[Term, ...]
    steps: tuple[Term, ...]
    merges: tuple[Term, ...]
    finishes: tuple[Term | None, ...]
    mapped: tuple[bool, ...]
    outputs: tuple[Term | None, ...]
    walked_leaves: frozenset[int]
    consts: tuple
    report: engine.AlgebraReport
    accumulated: tuple[tuple[Term | None, Term, Term] | None, ...] = ()
    """Each reduction's step as a mainloop's accumulator takes it (`rescaled_by`): its row factor (None for a
    sum that takes no rescale), the tile product's weights and values, extracted with the forms; None for a
    step of no such rule."""
    added: tuple[tuple[Term, Term, Term] | None, ...] = ()
    """Each reduction's step as a mainloop's own addition takes it (`summand`): its row factor, the tile's sum
    and the terms it sums (`summed_terms`), extracted with the forms; None for a step of no such rule."""
    merged: tuple[tuple[Term, Term] | None, ...] = ()
    """Each reduction's merge as a mainloop's own merge takes it (`merge_factors`): the factors its first and
    second states take, extracted with the forms; None for a merge of no such rule."""
    floors: tuple[float | None, ...] = ()
    """Each reduction's floor, the identity it is carried from where the declaration reads it only floored
    (`_floors`); None for every other."""


FORMS_HELD = 64
"""The derived forms one declaration keeps, its least recently traced dropped past them: a process's distinct
meshes, targets, numerics and tile shapes, each a saturation's seconds to derive again."""


def _role(reduction: Term) -> str:
    """A walked reduction's role in the carried state, as the declaration's reduction is made: a maximum's
    `max`, a sum's `sum`, a product's contracting the walked axis `contraction` (each the constructor that
    made it, `terms.reduce_of`)."""
    if terms.args_of(reduction, Term.dot) is not None:
        return "contraction"
    found = terms.reduce_of(reduction)
    if found is None or found[0] not in ("max", "sum"):
        raise Refused(f"{reduction} is no walked maximum, sum or contraction")
    return found[0]


def _traced(declaration: Reduction, names: tuple[str, ...], shapes: Mapping, context: tuple,
            traces: collections.OrderedDict) -> tuple:
    """Keep the trace and its typed terms together. Extraction and record binding append
    to the three output tables, so each use starts with fresh copies of just those tables."""
    ranges = declaration.indexed_ranges

    def traced():
        def named(*values):
            return declaration.function(**dict(zip(names, values, strict=True)))

        avals = [jax.ShapeDtypeStruct(*shapes[name]) for name in names]
        with jax.disable_jit():
            closed = jax.make_jaxpr(unintercepted(inlined(named, ranges=ranges)))(*avals)
        return closed, terms.region(closed, ranges)

    operands = tuple((name, tuple(shapes[name][0]), np.dtype(shapes[name][1])) for name in names)
    closed, region = _cache.holding(traces, (operands, context), traced, FORMS_HELD)
    return closed, dataclasses.replace(region, params=list(region.params), literals=list(region.literals),
                                       shapes=list(region.shapes))


def _derived(declaration: Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int],
             shapes: Mapping, accurate: bool, saturation: engine.Saturation, *, context: tuple,
             target: GpuTarget, classes: collections.OrderedDict, traces: collections.OrderedDict) -> _Forms:
    """The forms at one tile's `shapes` (the module's account), derived in `context` (what the caller read
    where it runs, `setting.context`, which keys them) and priced for `target` (`setting.target`): its
    class's (`_classed`: the forms derived at the class's canonical sizes, held in `classes` by the class,
    bound at these), where a caller holds its classes, else stored or derived afresh (`_held`)."""
    tile, admitted = _tile_of(declaration, names, walked_axes, shapes, accurate, saturation, context=context,
                              target=target, traces=traces)
    classed = _classed(tile, admitted, classes)
    return classed if classed is not None else _held(tile, admitted)[0]


def _tile_of(declaration: Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int], shapes: Mapping,
             accurate: bool, saturation: engine.Saturation, *, context: tuple, target: GpuTarget,
             traces: collections.OrderedDict) -> tuple[_Tile, tuple[rules.Rules, ...]]:
    """`declaration` traced at `shapes` (`_traced`, held in `traces`) and the rule sets its forms admit."""
    began = time.perf_counter()
    with recording() as facts:
        closed, region = _traced(declaration, names, shapes, context, traces)
    admitted = rules.admitted(accurate)
    # The fast class's alone: an accurate form holds its largest weight by a comparison of its scaled logits
    # (`softmax_of`'s `held`), so its scaled tile is formed anyway and its maximum's taken from it at no cost.
    if declaration.undifferentiated and not accurate and rules.admits(rules.UNDIFFERENTIATED):
        admitted = (*admitted, rules.UNDIFFERENTIATED)
    return _Tile(declaration, names, walked_axes, shapes, closed, region, accurate, saturation, began, facts,
                 context, target, traces), admitted


def class_key(declaration: Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int], shapes: Mapping,
              accurate: bool, saturation: engine.Saturation, *, context: tuple, target: GpuTarget,
              traces: collections.OrderedDict) -> tuple[Hashable, Hashable] | None:
    """The key `_classed` holds the record of `declaration`'s class at `shapes` by (`_shape_of`'s, beside the
    context and the rule sets it admits), from its trace alone, and the literals its opaque equations read,
    which a class's key does not hold (each tile's own, `Opaque.literals`); None where the sizes are no
    class's (`_classed` derives them on their own)."""
    tile, admitted = _tile_of(declaration, names, walked_axes, shapes, accurate, saturation, context=context,
                              target=target, traces=traces)
    if not rules.sourced(admitted):
        return None
    shaped = _shape_of(tile, (tile.context, tuple(sets.name for sets in admitted)))
    if shaped is None or _canonical(shaped) is None:
        return None
    return shaped.key, tuple(tuple(None if value is None else terms.parameter_key(value)
                                   for value in opaque.literals) for opaque in tile.region.opaque)


@dataclasses.dataclass(frozen=True)
class _Tile:
    """A declaration traced at one tile (`_derived`): what derives its forms there, stores them, and binds a
    record over its region."""

    declaration: Reduction
    names: tuple[str, ...]
    walked_axes: Mapping[str, int]
    shapes: Mapping
    closed: jcore.Jaxpr
    region: terms.Region
    accurate: bool
    saturation: engine.Saturation
    began: float
    facts: Facts
    """The facts the tile's trace read (`_facts.recording`): what a class its own sizes seed holds."""
    context: tuple
    """What its caller read where it runs (`setting.context`), which keys its forms."""
    target: GpuTarget
    """The device its forms are priced for (`setting.target`), whose pricing facts `context` holds."""
    traces: collections.OrderedDict
    traced: tuple[int, int, int] = dataclasses.field(init=False)

    def __post_init__(self):
        # Capture the table sizes before extraction or binding appends entries.
        object.__setattr__(self, "traced", (len(self.region.params), len(self.region.literals),
                                            len(self.region.shapes)))

    @functools.cached_property
    def inventory(self):
        return stored.inventory(self.region)

    @property
    def rescaled(self) -> frozenset[str]:
        """The exponentials a stored rescale may read (`stored._operated`)."""
        return frozenset() if self.declaration.rescale is None else frozenset(EXPONENTIALS.values())

    def assembled(self, spent: float = 0.0) -> Callable[..., _Forms]:
        """The forms a record's decoded terms assemble over the region (`_assembled`), timed from the tile's
        trace less `spent` (a class's canonical derivation the tile waited on, its own report's)."""
        return functools.partial(_assembled, region=self.region, closed=self.closed,
                                 walked_leaves=_walked_leaves(self.closed, self.names, self.walked_axes),
                                 began=self.began + spent)


def _held(tile: _Tile, admitted: tuple[rules.Rules, ...]) -> tuple[_Forms, dict | None]:
    """The forms at `tile`, stored or derived afresh and stored, and the record the store read or wrote
    (none where it reads and writes none). Under the extractor's oracle (`Passes.checked`, which `context`
    keys) an entry is one a derivation the oracle held wrote, keyed by the oracle's own inputs too
    (`extract.oracle`): its verdict, a function of the e-graph the key derives and of those, is the same
    evidence read as derived; a derivation it refuses (`extract.Dearer`, a solve HiGHS ends short) writes
    none."""
    declaration, names, shapes = tile.declaration, tile.names, tile.shapes
    # Stored across processes, keyed by everything the forms read (`stored.key`), its sets by their names
    # where the source registers them all (`rules.sourced`). Both derive from the one live set of rules.
    sourced = [sets.name for sets in admitted]
    name = None if not rules.sourced(admitted) else stored.key(tile.closed, tile.inventory, sourced, (
        names, tuple(sorted(tile.walked_axes.items())),
        tuple((n, tuple(shapes[n][0]), np.dtype(shapes[n][1]).name) for n in names), tile.accurate,
        (tile.saturation.growth, tile.saturation.depth), declaration.walked, declaration.exponent,
        tuple(sorted(declaration.ranges.items())), declaration.exact, declaration.rescale is None,
        declaration.lag, tile.context, extract.solver(exact=declaration.exact)))
    if name is not None and (
            read := stored.loaded(name, tile.region, tile.assembled(), rescaled=tile.rescaled)) is not None:
        return read
    made = _derived_afresh(tile, admitted)
    if name is None:
        records.record_stored("unstorable")
        return made, None
    return made, stored.stored(name, made.region, *tile.traced, _encoded(made))


def _derived_afresh(tile: _Tile, admitted: tuple[rules.Rules, ...]) -> _Forms:
    """Open a pooled Rust `RimeEGraph` session with the derivation's rulesets and saturate the tile."""
    plan = _schedule_for(tile.region, rescaled=tile.declaration.rescale is not None)
    builtin, extra = engine.split_rulesets(admitted)
    header = _rime.algebra_derive_header(
        scaled=plan.rescaled,
        rescaling=plan.rescaled,
        include_moments=plan.moments,
        admitted=builtin,
        extra_rulesets=extra,
    )
    with _rime.RimeEGraph(header) as session:
        return _derived_on(session, tile, admitted, plan)


def _derived_on(session, tile: _Tile, admitted: tuple[rules.Rules, ...],
                plan: _DerivationPlan) -> _Forms:
    region, closed, names, walked_axes = tile.region, tile.closed, tile.names, tile.walked_axes
    builder = ProgramBuilder()
    _register(session, builder, region, closed, names, walked_axes, moments=plan.moments)

    walking_sched = (
        f"(run-schedule (saturate (seq (run {plan.walking_id}) (run rs_moment_walking))))"
        if plan.moments
        else f"(run-schedule (saturate {plan.walking_id}))"
    )
    session.run(walking_sched)
    _register_local_opaques(session, builder, region, walking_sched)
    session.run("(run-schedule (saturate rs_plain_walked))")
    reductions = _walked_reductions(session, builder, region)
    if tile.declaration.lag is not None and not _lag_cancels(region, reductions, tile.declaration.lag):
        raise Refused(f"a walk lagging its maximum by {tile.declaration.lag} returns that maximum, or reads "
                      "it in an output other than a quotient of two of its walked sums, which its lagging "
                      "anchor leaves stale")
    _register_reduction_slots(session, builder, region, reductions, moments=plan.moments,
                              lag=tile.declaration.lag)
    outputs = list(region.outputs)
    along = [term is not None and _walked(session, builder, term) for term in outputs]
    for term, is_along in zip(outputs, along, strict=True):
        if is_along and term is not None:
            handle = builder.bind(term)
            if prog := builder.take_program():
                session.run(prog)
            if not session.check(f"(local {handle})"):
                raise Refused("an output along the walked axis reads a walked reduction: no tile holds it")

    roots = [
        *(state.stepped() for state in reductions),
        *(state.merged() for state in reductions),
        *(term.finished() for term, is_along in zip(outputs, along, strict=True)
          if term is not None and not is_along),
    ]
    root_handles = [builder.bind(root) for root in roots]
    if prog := builder.take_program():
        session.run(prog)

    schedule = cost.walk(tile.target)
    floors = _floors(session, builder, region, reductions)
    shapes_inner = (
        "(saturate (seq (run rs_derived_shapes) (run rs_moment_shapes)))"
        if plan.moments
        else "(saturate rs_derived_shapes)"
    )
    walk_inner = (
        f"(saturate (seq (run {plan.walking_id}) (run rs_moment_walking)))"
        if plan.moments
        else f"(saturate {plan.walking_id})"
    )
    facts_sched = f"(run-schedule (seq (saturate rs_facts) {shapes_inner} {walk_inner} (saturate rs_floored)))"
    _decoupled_through(session, region, facts_sched, plan.decoupled_id, plan.moments)

    sat_rules = [
        *((sets.name, sets.ruleset) for sets in admitted),
        (plan.decoupled_name, plan.decoupled_id),
        *(("moment decoupled", "rs_moment_decoupled") for _ in range(int(plan.moments))),
    ]
    sat_report = session.saturate(
        facts_sched,
        sat_rules,
        region.equations,
        region.depth,
        always_run_facts=True,
        growth=tile.saturation.growth,
        iter_depth=tile.saturation.depth,
    )

    step_handles = [builder.bind(reduction.stepped()) for reduction in reductions]
    merge_handles = [builder.bind(reduction.merged()) for reduction in reductions]
    if prog := builder.take_program():
        session.run(prog)

    accumulating = [idx for idx, sh in enumerate(step_handles) if session.has_value(f"(weighed {sh})")]
    adding = [idx for idx, sh in enumerate(step_handles) if session.has_value(f"(summand {sh})")]
    rescaling = [idx for idx, sh in enumerate(step_handles) if session.has_value(f"(rescaled_by {sh})")]
    part_exprs: list[str] = []
    for idx, sh in enumerate(step_handles):
        if idx in accumulating:
            if idx in rescaling:
                part_exprs.append(f"(rescaled_by {sh})")
            part_exprs.append(f"(weighed {sh})")
            part_exprs.append(f"(weighted {sh})")
        elif idx in adding:
            part_exprs.append(f"(rescaled_by {sh})")
            part_exprs.append(f"(summand {sh})")
            part_exprs.append(f"(summed_terms {sh})")
    merging = [idx for idx, mh in enumerate(merge_handles) if session.has_value(f"(merge_factors {mh})")]
    for idx in merging:
        mh = merge_handles[idx]
        part_exprs.append(f"(merge_factors {mh})")
        part_exprs.append(f"(merge_second {mh})")

    all_items = [*root_handles, *part_exprs]
    vec_expr = "(vec-empty)" if not all_items else f"(vec-of {' '.join(all_items)})"
    session.run(f'(set (rime_root "derive") (TermBundle {vec_expr}))')

    leaves_payload, params_payload = cost.region_payload(region, tile.target)
    checked = ALGEBRA.value.checked
    outcome = session.extract_priced(
        tile.target,
        "walk",
        leaves_payload,
        params_payload,
        root_name="derive",
        forbid_derivation_markers=True,
        exact=tile.declaration.exact,
        checked=checked,
    )
    chosen_bundle, _, total_work, _, total_extra = extract.resolve_outcome(
        outcome, exact=tile.declaration.exact, checked=checked
    )
    chosen = engine.extract_bundle_forms(chosen_bundle)
    after = cost.Seconds(total_work, schedule, total_extra)

    held = iter(chosen[len(roots):])
    accumulated, added = [], []
    for index in range(len(reductions)):
        accumulated.append(((next(held) if index in rescaling else None), next(held), next(held))
                           if index in accumulating else None)
        added.append((next(held), next(held), next(held)) if index in adding else None)
    merged = [(next(held), next(held)) if index in merging else None for index in range(len(reductions))]
    chosen = chosen[:len(roots)]
    if not math.isfinite(after.value):
        unwritten = next(root for root, form in zip(roots, chosen, strict=True)
                         if any(terms.made_by(term) in _READINGS for term in terms.subterms(form)))
        raise Refused(f"no rule writes {unwritten} in the language: a walked reduction read other than by a "
                      "monoid or a decoupled exponent")
    report = engine.report_from_rust(sat_report, tile.began, after=after.value)
    count = len(reductions)
    steps, merges, finished = chosen[:count], chosen[count:2 * count], iter(chosen[2 * count:])
    finishes = tuple(None if term is None or is_along else next(finished)
                     for term, is_along in zip(outputs, along, strict=True))
    walked_leaves = _walked_leaves(closed, names, walked_axes)
    if (unread := _unread(finishes, merges, walked_leaves)) is not None:
        raise Refused(unread)
    return _Forms(region, reductions, tuple(steps), tuple(merges), finishes, tuple(along), tuple(outputs),
                  walked_leaves, tuple(closed.consts), report, tuple(accumulated), tuple(added),
                  tuple(merged), floors)


def _walked_leaves(closed, names: tuple[str, ...], walked_axes: Mapping[str, int]) -> frozenset[int]:
    """The region's leaves the walked operands occupy (`_Forms.walked_leaves`), past its captured
    constants."""
    first = len(closed.consts)
    return frozenset(first + index for index, name in enumerate(names) if name in walked_axes)


def _unread(finishes: Sequence[Term | None], merges: Sequence[Term],
            walked_leaves: frozenset[int]) -> str | None:
    """Why a finish or a merge reads a walked operand, which no tile holds there; None where none does."""
    if any(form is not None and _reads_leaves(form) & walked_leaves for form in finishes):
        return "an output reads a walked operand outside every walked reduction"
    if any(_reads_leaves(form) & walked_leaves for form in merges):
        return "a merge reads a walked operand: no tile is there to read"
    return None


_TERMS = ("reductions", "steps", "merges")
"""The forms' fields of terms (`_Forms`), each a tuple of them."""
_PARTS = ("accumulated", "added", "merged")
"""The forms' fields of a reduction's mainloop parts (`_Forms`), each a tuple of a part's terms or None."""


def _encoded(made: _Forms) -> Callable[..., Mapping[str, object]]:
    """`made`'s forms as the store writes them (`stored.stored`), given its codec: each term by `term` (its
    index in the entry's table), a term or None by `maybe`, a value by `value`; its region traced again on
    reading."""
    def encoded(*, term: Callable, maybe: Callable, value: Callable) -> Mapping[str, object]:
        report = made.report
        return {**{field: [term(form) for form in getattr(made, field)] for field in _TERMS},
                "finishes": [maybe(form) for form in made.finishes],
                **{field: [None if part is None else [maybe(form) for form in part]
                           for part in getattr(made, field)] for field in _PARTS},
                "floors": [value(floor) for floor in made.floors],
                "mapped": list(made.mapped),
                "report": [report.equations, list(report.admitted),
                           [list(pair) for pair in sorted(report.fired.items())],
                           list(report.limits), report.iterations, report.nodes, report.limited,
                           value(report.before), value(report.after)]}
    return encoded


def _assembled(record: Mapping, *, decoded: stored._Decoded, value: Callable, region: terms.Region, closed,
               walked_leaves: frozenset[int], began: float) -> _Forms:
    """The forms a stored `record` holds (`stored.loaded`) over `region`, `closed`'s region (its appended
    parameters, literals and terms already decoded beside it): each form by its term's index, reading only
    the states its form reads (`decoded`'s sides: a region's term none, a step's, a step's parts' and a
    finish's the walk's own, a merge's and its factors' either walk's), each count, part's arity and report's
    field the forms state, a finish for each output a tile's walk finishes (none for a literal or a mapped
    one) and no finish or merge reading a walked operand (`_unread`, of `walked_leaves`), as a derivation
    holds them (`ValueError` otherwise); its report the derivation's as stored, reused
    (`AlgebraReport.reused`), its seconds the reading's."""
    count = len(record["reductions"])
    outputs = len(region.outputs)
    counts = (len(record["steps"]), len(record["merges"]), *(len(record[field]) for field in _PARTS))
    if (counts != (count,) * 5 or (len(record["finishes"]), len(record["mapped"])) != (outputs, outputs)
            or len(record["floors"]) != len(record["reductions"])
            or not all(isinstance(mapped, bool) and not (mapped and output is None)
                       for mapped, output in zip(record["mapped"], region.outputs, strict=True))):
        raise ValueError("an entry whose forms' counts are not its region's")
    equations, admitted, fired, limits, iterations, nodes, limited, before, after = record["report"]
    if not (all(isinstance(held, list) for held in (admitted, fired, limits))
            and all(stored.integral(number) for number in (equations, iterations, nodes, *limits))
            and len(limits) == 2 and isinstance(limited, bool)
            and all(isinstance(name, str) for name in admitted)
            and all(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and stored.integral(pair[1]) for pair in fired)):
        raise ValueError("an entry whose report is not a derivation's")
    floors = tuple(map(value, record["floors"]))
    before, after = value(before), value(after)
    if not all(number is None or isinstance(number, numbers.Real) for number in (*floors, before, after)):
        raise ValueError("an entry whose floors or costs are not numbers")
    report = engine.AlgebraReport(equations, tuple(admitted), dict(fired), tuple(limits), iterations, nodes,
                                   limited, before, after, time.perf_counter() - began, reused=True)

    def parts(field: str, sides: tuple[int, ...], arity: int, optional: frozenset[int]) -> tuple:
        # Each part of a reduction's, None or `arity` terms, the ones `optional` places may be None.
        made = []
        for part in record[field]:
            if part is not None and len(part) != arity:
                raise ValueError(f"a {field} part of {len(part)} terms, not {arity}")
            made.append(None if part is None else tuple(
                decoded.maybe(form, sides=sides) if at in optional else decoded(form, sides=sides)
                for at, form in enumerate(part)))
        return tuple(made)

    reductions = tuple(decoded(form, sides=()) for form in record["reductions"])
    merges = tuple(decoded(form, sides=(0, 1)) for form in record["merges"])
    finishes = tuple(decoded.maybe(form, sides=(0,)) for form in record["finishes"])
    if any((form is None) != (output is None or mapped)
           for form, output, mapped in zip(finishes, region.outputs, record["mapped"], strict=True)):
        raise ValueError("an entry whose finishes are not its outputs'")
    if (unread := _unread(finishes, merges, walked_leaves)) is not None:
        raise ValueError(unread)
    return _Forms(region, reductions, tuple(decoded(form, sides=(0,)) for form in record["steps"]),
                  merges, finishes, tuple(record["mapped"]), tuple(region.outputs), walked_leaves,
                  tuple(closed.consts), report, parts("accumulated", (0,), 3, frozenset({0})),
                  parts("added", (0,), 3, frozenset()), parts("merged", (0, 1), 2, frozenset()),
                  floors)


SIZED_PARAMETERS = ("shape", "new_sizes", "slice_sizes")
"""The parameters an equation states extents by (a broadcast's, a reshape's, a dynamic slice's): symbols in a
class's key (`_shape_of`), and its canonical sizes' mapped to another size of the class (`_classed`); every
other parameter's value its own."""


@dataclasses.dataclass(frozen=True)
class _Shape:
    """A traced region's structure as a class of its sizes keys it (`_shape_of`): its key, the extents past
    one it holds in the order they are first read (each a symbol in the key), and whether a fact a derivation
    states reads each one's power (`_summed`), which the key then holds."""

    key: Hashable
    sizes: tuple[int, ...]
    summed: tuple[bool, ...]


class Diverged(AssertionError):
    """A class's forms bound at sizes of it state tables a derivation afresh there does not (`_checked`): the
    facts its key reads of the sizes (`_shape_of`) do not hold every fact a derivation states of them."""


def _shape_of(tile: _Tile, parts: Hashable) -> _Shape | None:
    """`region`'s structure (`closed`'s, read beside `parts`, held as they are) with each extent past one a
    symbol, numbered as first read, and what the facts a derivation states read of its sizes beside them:
    the power of two (`rules.log2_of`) of each symbol a reduction or a product sums along (`_summed`: no
    rule reads another's), the order of their values (a table built in it, `engine._products`, and what
    an extraction weighs one extent against another by), each reduction's length's power and whether it
    counts exactly, and each product's contracted length's power and whether it is at most 256
    (`engine.reduced`, `engine.contracted`, the facts' own); every other value its own.
    Two regions of one key differ in their sizes alone, and a derivation states of each the same facts but
    for its extents (an extent of none or one its own in the key), each rule reading an extent only as one
    (equal to another, ordered, a summed one's power): forms derived at one compute the declaration at the
    other (`_classed`). An equation outside the language is keyed by its primitive and its parameters as
    they are (a platform's index, which a wide CPU sum's switch reads), so two regions of one key hold it
    alike. None where such a parameter is a part a key holds by identity, as any other, or where a captured
    constant is one no host holds (an outer trace's)."""
    closed, region = tile.closed, tile.region
    if not all(isinstance(const, (np.ndarray, np.generic, bool, int, float)) for const in closed.consts):
        return None
    written = tile.inventory
    if written is None:
        return None
    inventory, at = written

    def named(key) -> tuple[int, int | str]:
        # A term by its index in the inventory's table, read in no text (a term's text is its whole tree's).
        return (0, at[key]) if key in at else (1, repr(key))

    sizes: dict[int, int] = {}

    def symbol(size) -> int | tuple[str, int]:
        size = int(size)
        return size if size < 2 else ("extent", sizes.setdefault(size, len(sizes)))

    table, outputs, opaque, shaped, params = inventory
    shaped = [[term, [symbol(size) for size in extent]] for term, extent in shaped]
    params = [(name, {field: (tuple(symbol(size) for size in value)
                              if field in SIZED_PARAMETERS and value is not None else value)
                      for field, value in values.items()}) for name, values in params]
    coarse = [(engine.reduced(region, term), engine.contracted(region, term)) for term, _ in region.shapes]
    held = list(sizes)
    summed = _summed(region)
    outside = [(each.equation.primitive.name, each.equation.params) for each in region.opaque]
    stated = terms.plain_key((
        stored.written_digest(table, outputs, opaque), outside, shaped, params, coarse,
        [max(size - 1, 0).bit_length() if size in summed else None for size in held],
        sorted(range(len(held)), key=held.__getitem__), region.leaves, region.depth, region.equations,
        [stored.encoded_value(np.asarray(value)) for value in region.literals],
        [stored.encoded_value(np.asarray(value)) for value in region.literal_outputs],
        sorted((named(key), np.dtype(dtype).name) for key, dtype in region.dtypes.items()),
        sorted((named(key), repr(held_bound)) for key, held_bound in region.magnitudes.items()),
        sorted((named(key), repr(apart)) for key, apart in region.floors.items()),
        sorted(map(named, region.nonnegative)), sorted(map(named, region.unplaced_full_fp32)),
        [(terms.key(narrow), terms.key(original)) for narrow, original in region.exact_roundtrips],
        sorted((index, repr(product)) for index, product in region.products.items()),
        sorted(region.stock.items()), len(closed.jaxpr.constvars),
        [stored.encoded_value(np.asarray(const)) for const in closed.consts]))
    return None if stated is None else _Shape((stated, parts), tuple(held),
                                              tuple(size in summed for size in held))


def _summed(region: terms.Region) -> set[int]:
    """The extents a reduction of `region` reduces along or a product of it contracts: the ones whose power a
    fact a derivation states reads (a sum's or a contraction's length, `engine.reduced`, `engine.contracted`,
    and `rules.log2_of` of a sum's or a contraction's axis, as a rule's new sum or product sums along one of
    them), every other extent read by a rule only as itself (equal to another or not)."""
    found: set[int] = set()
    for term, _ in region.shapes:
        if (args := terms.args_of(term, Term.reduce)) is not None:
            axes = region.params[terms.integer(args[3])][1]["axes"]
        elif (args := terms.args_of(term, Term.dot)) is not None:
            (axes, _), _ = region.params[terms.integer(args[2])][1]["dimension_numbers"]
        else:
            continue
        operand = region.shape(args[0])
        found.update(int(operand[axis]) for axis in axes)
    return found


def _canonical(shaped: _Shape) -> tuple[int, ...] | None:
    """The canonical sizes of a class (`_shape_of`'s, of its extents past one), each above the one below it,
    so their order holds: a summed extent (`_Shape.summed`) the top of its power of two's range (`2**p`, `p`
    its `rules.log2_of`), less one for each summed extent of its power above it; any other the greatest power
    of two below the extent above it, or past the largest summed one the least power of two above the extent
    below it, so a class of powers of two derives at sizes it holds. None where a summed extent falls out of
    its range or the order does not hold. A function of the class alone: every size of it derives at the
    same sizes, whichever the process derives first."""
    order = sorted(zip(shaped.sizes, shaped.summed, strict=True))
    above: collections.Counter[int] = collections.Counter()
    canonical: dict[int, int] = {}
    for size, summed in reversed(order):
        if summed:
            power = (size - 1).bit_length()
            canonical[size] = (1 << power) - above[power]
            above[power] += 1
    top = max((place for place, (_, summed) in enumerate(order) if summed), default=-1)
    floor = canonical[order[top][0]] if top >= 0 else 1
    for size, _ in order[top + 1:]:
        canonical[size] = floor = 1 << floor.bit_length()
    ceiling = 1
    for size, summed in reversed(order[:top + 1]):
        if not summed:
            if ceiling <= 2:
                # No power of two past one under it: the class's order holds at no canonical sizes.
                return None
            canonical[size] = 1 << ((ceiling - 1).bit_length() - 1)
        ceiling = canonical[size]
    floor = 1
    for size, summed in order:
        if canonical[size] <= floor or (summed and canonical[size] <= 1 << ((size - 1).bit_length() - 1)):
            return None
        floor = canonical[size]
    return tuple(canonical[size] for size in shaped.sizes)


def _resized(values: Mapping, sizes: Mapping[int, int]) -> dict:
    """A parameter's `values` with each extent of its sized fields (`SIZED_PARAMETERS`) its size in `sizes`
    (one past none its own)."""
    return {field: (tuple(int(size) if int(size) < 2 else sizes[int(size)] for size in value)
                    if field in SIZED_PARAMETERS and value is not None else value)
            for field, value in values.items()}


def _classed(tile: _Tile, admitted: tuple[rules.Rules, ...], classes: collections.OrderedDict
             ) -> _Forms | None:
    """The forms at `tile` its class's canonical sizes hold (`_canonical`), bound over its region as a stored
    entry's are (`stored.bound`, each appended parameter's extents mapped to its sizes, `_resized`): the same
    forms for every size of a class however a process came to them, one derivation a class. A class's record
    is held in `classes` by the class's key (its traced structure and parts, `_shape_of`, `context` among
    them: never by the canonical sizes alone, whose trace may read what a shape does not), through
    `_cache.holding`, with the facts its canonical trace read checked where it is taken; a size of a known
    class traces nothing more, an unknown one derives its class (`_class_record`). A size other than the
    canonical ones is held by the oracle to a derivation afresh there (`_checked`). None where the class has
    no canonical sizes or record; where a set the source does not register is admitted (a set registered at
    run time states no class's contract, `rules.sourced`)."""
    if not rules.sourced(admitted):
        return None
    parts = (tile.context, tuple(sets.name for sets in admitted))
    shaped = _shape_of(tile, parts)
    sizes = None if shaped is None else _canonical(shaped)
    if shaped is None or sizes is None:
        return None
    # The canonical sizes asked themselves derive in the making, their own forms taken as they are.
    own: list[_Forms] = []
    began = time.perf_counter()
    record = _cache.holding(classes, shaped.key,
                            lambda: _class_record(tile, admitted, parts, shaped, sizes, own), FORMS_HELD)
    if own:
        return own[0]
    if record is None:
        return None
    spent = time.perf_counter() - began
    back = dict(zip(sizes, shaped.sizes, strict=True))
    made = stored.bound(record, tile.region, tile.assembled(spent), rescaled=tile.rescaled,
                        resized=None if sizes == shaped.sizes else functools.partial(_resized, sizes=back))
    if ALGEBRA.value.checked and sizes != shaped.sizes:
        # A size the class's record was derived at binds it unresized: nothing for the oracle to hold.
        _checked(record, back, tile, admitted)
    return made


def _class_record(tile: _Tile, admitted: tuple[rules.Rules, ...], parts: Hashable, shaped: _Shape,
                  sizes: tuple[int, ...], own: list[_Forms]) -> dict | None:
    """A class's record (`stored.record_of`'s, the one the store read or wrote where it did), its forms
    derived at its canonical `sizes` (`_held`): `tile`'s own where they are its sizes (its forms put in
    `own`, the facts its trace read recorded as this making's), else the declaration traced there (a probe of
    sizes no caller asked for: whatever it raises leaves the class to each size's own derivation), held to
    the class's key and to those sizes, its report recorded as a derivation's and timed apart. None where it
    does not hold or the codec states no record."""
    there = tile
    if sizes == shaped.sizes:
        replay(tile.facts)
    else:
        to = dict(zip(shaped.sizes, sizes, strict=True))
        shapes = {name: (tuple(int(size) if int(size) < 2 else to[int(size)] for size in shape), dtype)
                  for name, (shape, dtype) in tile.shapes.items()}
        began = time.perf_counter()
        try:
            # Within the class's making, whose recording holds what this trace reads. A declaration's own
            # code may refuse sizes it was never written for (a shape JAX's ops reject, an index past one).
            closed, region = _traced(tile.declaration, tile.names, shapes, tile.context, tile.traces)
        except (TypeError, ValueError, IndexError) as untraced:
            _log.info("a class's canonical sizes do not trace, derived at its own: %s", untraced)
            return None
        there = dataclasses.replace(tile, shapes=shapes, closed=closed, region=region, began=began, facts={})
        traced_there = _shape_of(there, parts)
        if traced_there is None or traced_there.key != shaped.key or traced_there.sizes != sizes:
            return None
    made, record = _held(there, admitted)
    if there is tile:
        own.append(made)
    else:
        records.record_rewrite(made.report)
    if record is not None:
        return record
    try:
        return stored.record_of(made.region, *there.traced, _encoded(made))
    except stored.Unstated as unstated:
        _log.info("a class's forms not bound past its canonical sizes: %s", unstated)
        return None


def _checked(record: Mapping, back: Mapping[int, int], tile: _Tile,
             admitted: tuple[rules.Rules, ...]) -> None:
    """The oracle's hold of a class's `record` bound at `tile` (`_classed`'s, its extents mapped by `back`)
    to a derivation of its own there (`_held`: stored where the oracle held one, else derived afresh): the
    tables it appends are the ones the class's bound (each fact it states of these sizes the one the class's
    canonical sizes stated, mapped); `Diverged` otherwise."""
    _, original = _traced(tile.declaration, tile.names, tile.shapes, tile.context, tile.traces)
    own = dataclasses.replace(tile, region=original)
    made, fresh = _held(own, admitted)
    if fresh is None:
        try:
            fresh = stored.record_of(made.region, *own.traced, _encoded(made))
        except stored.Unstated as unstated:
            _log.info("a class's tables not held to a derivation's: %s", unstated)
            return
    bound = [stored.encoded_parameter(primitive, _resized(values, back))
             for primitive, values in map(stored.parameter, record["params"])]
    if (fresh["params"], fresh["literals"]) != (bound, record["literals"]):
        raise Diverged(f"a class's tables at {tile.shapes} are not a derivation's there")


def _decoupled_through(session, region: terms.Region, facts_sched: str, decoupled_id: str,
                       moments: bool) -> None:
    """The derivation's readings run through `region`'s terms alone first (`decoupled`, its facts saturated
    after each pass): each reading meets the language at the region's depth, before the engine's sets grow
    the graph toward their limits, so a limit the engine reaches never stops a form."""
    step_cmd = (
        f"(run-schedule (seq (run {decoupled_id}) (run rs_moment_decoupled)))"
        if moments
        else f"(run-schedule (run {decoupled_id}))"
    )
    for _ in range(4 * max(region.depth, 1) + 8):
        session.run(facts_sched)
        updated, _ = session.run(step_cmd)
        if not updated:
            break
    session.run(facts_sched)


def _register_reduction_slots(session, builder: ProgramBuilder, region: terms.Region,
                              reductions: tuple[Term, ...], *, moments: bool = True,
                              lag: float | None = None) -> None:
    """Assign each walked reduction its state slot, retype, state shapes and broadcast layouts, and the moment
    rules' resources where a walked sum reads the walk beyond its tile (a central moment)."""
    for index, term in enumerate(reductions):
        builder.emit_set("slot", (term,), index)
        region.params.append((jax.lax.convert_element_type_p, {
            "new_dtype": region.dtypes[terms.key(term)], "weak_type": False, "sharding": None}))
        builder.emit_set("retype", (index,), len(region.params) - 1)
        extent = shape_sexpr(region.shape(term))
        for side in (0, 1):
            builder.emit_set("shape", (Term.state(index, side),), extent)
        if _role(term) == "max":
            _emit_lag_facts(builder, region, term, lag)
    if prog := builder.take_program():
        session.run(prog)
    _emit_lift_facts(session, builder, region, reductions)
    if prog := builder.take_program():
        session.run(prog)
    if moments and any(
        (h := builder.handle_of(reduction)) is not None
        and session.check(f"(summed {h})")
        and not session.check(f"(local_of {h})")
        and not session.has_value(f"(anchored {h})")
        for reduction in reductions
    ):
        derive_moments.register_moment_resources(session, builder, region, reductions)


def _axis_moves(primitive, params: Mapping, layout: tuple | None) -> tuple[list[int | None], ...] | None:
    """Where each axis of each operand of an equation of `primitive` at `params` lies in its output, its
    operands' `layout` (`Region.layouts`): a layout's (a broadcast's, a transpose's, a squeeze's or reshape's
    moving unit axes alone, None for each axis it moves otherwise), a reduction's (None where it reduces), a
    product's (its batch axes, then each operand's free axes, None where it contracts); None for an operation
    that moves no axis (an entrywise one's), one stated nowhere, or one whose operands' layout is not held.
    The one statement of these moves, which the rules' facts (`_param_move_facts`) and a lag's placement of
    its scales (`_Anchored`) read."""
    declared = terms.OPERATIONS.get(primitive)
    kind = None if declared is None else declared.kind
    if primitive is jax.lax.broadcast_in_dim_p:
        return ([int(axis) for axis in params["broadcast_dimensions"]],)
    if primitive is jax.lax.transpose_p:
        permutation = list(params["permutation"])
        return ([permutation.index(axis) for axis in range(len(permutation))],)
    if layout is None:
        return None
    if primitive in (jax.lax.squeeze_p, jax.lax.reshape_p):
        pairs = dict(_moved(primitive, params, layout))
        return ([pairs.get(axis) for axis in range(len(layout))],)
    if kind == "reduction":
        reduced = {int(axis) for axis in params["axes"]}
        return ([None if axis in reduced else axis - sum(other < axis for other in reduced)
                 for axis in range(layout[0])],)
    if kind == "product":
        contracted, batch = params["dimension_numbers"]
        free = [[axis for axis in range(rank) if axis not in contracted[at] and axis not in batch[at]]
                for at, rank in enumerate(layout)]
        return tuple([batch[at].index(axis) if axis in batch[at] else None if axis in contracted[at]
                      else len(batch[at]) + sum(map(len, free[:at])) + free[at].index(axis)
                      for axis in range(rank)] for at, rank in enumerate(layout))
    return None


def _emit_param_move_facts(builder: ProgramBuilder, region: terms.Region) -> None:
    """Emits facts for how each parameter in `region.params` moves, reduces, or contracts axes."""
    layouts = region.layouts
    for index, (primitive, params) in enumerate(region.params):
        declared = terms.OPERATIONS.get(primitive)
        kind = None if declared is None else declared.kind
        if kind in ("binary", "unary", "comparison", "cast"):
            builder.emit_relation("keeps", index)
            continue
        moves = _axis_moves(primitive, params, layouts.get(index))
        if moves is None:
            continue
        if kind == "product":
            sides = (("left_of", "contracts_left"), ("right_of", "contracts_right"))
            for side, (placed, contracting) in enumerate(sides):
                for axis, to in enumerate(moves[side]):
                    if to is None:
                        builder.emit_relation(contracting, index, axis)
                    else:
                        builder.emit_relation(placed, index, axis, to)
        else:
            moving = "reduces" if kind == "reduction" else "lays"
            for axis, to in enumerate(moves[0]):
                if to is not None:
                    builder.emit_relation(moving, index, axis, to)


def _register(session, builder: ProgramBuilder, region: terms.Region, closed, names, walked_axes, *,
              moments: bool = True) -> None:
    """Emits all region and derivation walking facts into `builder` and runs them in `session`."""
    engine.emit_region(builder, region, include_summed=False)
    _emit_least_facts(builder, region)
    _emit_param_move_facts(builder, region)
    for index in range(len(region.params)):
        for moves in ("lays", "reduces", "left_of", "right_of"):
            builder.emit_relation(moves, index, -1, -1)
    for index in range(len(closed.jaxpr.constvars)):
        leaf = Term.leaf(index)
        builder.emit_relation("local", leaf)
        builder.emit_relation("unwalked", leaf)
    first = len(closed.jaxpr.constvars)
    for index, input_name in enumerate(names):
        leaf = Term.leaf(first + index)
        builder.emit_relation("local", leaf)
        if input_name in walked_axes:
            builder.emit_set("walked", (leaf,), walked_axes[input_name])
        else:
            builder.emit_relation("unwalked", leaf)
    for index, value in enumerate(region.literals):
        literal = Term.literal(index)
        builder.emit_relation("local", literal)
        builder.emit_relation("unwalked", literal)
        if not terms.typed_key(value) and np.all(np.asarray(value) == 0):
            builder.emit_relation("zero", literal)
    if moments:
        derive_moments.emit_moment_facts(builder, region)
    if prog := builder.take_program():
        session.run(prog)


def _emit_least_facts(builder: ProgramBuilder, region: terms.Region) -> None:
    """Emits each floating value's dtype's least finite value (`least_anchor`)."""
    empty = shape_sexpr(())
    floors: dict[np.dtype, int] = {}
    seen: set[Hashable] = set()
    for term, _ in list(region.shapes):
        named = terms.key(term)
        if named in seen:
            continue
        seen.add(named)
        dtype = region.dtypes.get(named)
        if dtype is None or not jnp.issubdtype(dtype, jnp.floating):
            continue
        if dtype not in floors:
            region.literals.append(np.asarray(jnp.finfo(dtype).min, dtype))
            floors[dtype] = len(region.literals) - 1
            literal = Term.literal(floors[dtype])
            region.shaped(literal, ())
            builder.emit_set("shape", (literal,), empty)
        builder.emit_set("least_anchor", (term,), floors[dtype])


def _moved(primitive, params, before: tuple) -> list[tuple[int, int]]:
    """The surviving axes of a squeeze or a reshape that only moves unit axes."""
    if primitive is jax.lax.squeeze_p:
        kept = [axis for axis in range(len(before)) if axis not in params["dimensions"]]
        return list(zip(kept, range(len(kept)), strict=True))
    after = params["new_sizes"]
    order = params["dimensions"] if params.get("dimensions") is not None else range(len(before))
    source = [axis for axis in order if before[axis] != 1]
    target = [axis for axis, size in enumerate(after) if size != 1]
    if [before[axis] for axis in source] != [after[axis] for axis in target]:
        return []
    return list(zip(source, target, strict=True))


def _laid_off(term: Term) -> Term:
    """`term` past the casts and layouts that make it, which change nothing it holds (`_peeled`'s term)."""
    return _peeled(term)[0]


def _guarded_total(term: Term, sums: set[Hashable], zero: Callable[[Term], bool]) -> Term | None:
    """The total an empty row's guard (`term`) selects: `jnp.where(total == 0, 1, total)` (or `total != 0`,
    its cases the other way), the total a walked sum (of `sums`, by key) of exponentials alone, which is zero
    only where its row is empty at any anchor (its largest weight 1 at the true maximum, at least 1 at one
    lagging within the lag), its exact comparison with zero (`zero`) of the very value it selects, laid out
    alike (`_peeled`: each entry compares the entry it selects), and the literal taken just where it is
    zero; None for any other term. A comparison with another value (`total > 2`), of another layout of the
    total (`where(A.T == 0, 1, A)`: another row's), or a total of other values (a contraction zero over zero
    values), reads the anchor's scale: the lag would move its rows."""
    selected = terms.args_of(term, Term.select)
    if selected is None:
        return None
    condition, outer = _peeled(selected[0])
    compared = terms.args_of(condition, Term.compare)
    if compared is None:
        return None
    otherwise, chosen = selected[1:]
    left, right = compared[0], compared[2]
    tested = right if zero(_laid_off(left)) else left if zero(_laid_off(right)) else None
    taken = {"eq": (chosen, otherwise), "ne": (otherwise, chosen)}.get(terms.text(compared[1]))
    if tested is None or taken is None or terms.made_by(_laid_off(taken[0])) != terms.ref(Term.literal):
        return None
    (total, laid), (held, inner) = _peeled(taken[1]), _peeled(tested)
    if terms.key(total) not in sums or terms.key(held) != terms.key(total) or laid != outer + inner:
        return None
    reduced = terms.args_of(total, Term.reduce)
    if reduced is None or terms.text(reduced[1]) != "sum":
        return None
    exponential = terms.args_of(_laid_off(reduced[0]), Term.unary)
    return taken[1] if exponential is not None and terms.text(exponential[1]) in ("exp", "exp2") else None


def _peeled(term: Term) -> tuple[Term, tuple]:
    """`term` past the casts and layouts that make it, and each of them, outermost first: two values of one
    term laid out by the same steps hold it alike at every entry."""
    steps = []
    while True:
        if (converted := terms.args_of(term, Term.convert)) is not None:
            steps.append(("convert", terms.integer(converted[1])))
            term = converted[0]
        elif (laid := terms.args_of(term, Term.shaped)) is not None:
            steps.append(("shaped", terms.text(laid[1]), terms.integer(laid[2])))
            term = laid[0]
        else:
            return term, tuple(steps)


def _lag_cancels(region: terms.Region, reductions: tuple[Term, ...], lag: float) -> bool:
    """Whether a walk may lag its maxima (`Reduction.lag`): every output that reads one is a quotient of two
    of its walked sums carrying one scale of the lagging anchor at each entry, which cancels: each side reads
    the maxima through the same exponentials alone, as factors, each exponential's axes placed alike in the
    quotient (`_Anchored.scale`), the denominator past an empty row's guard (`_guarded_total`); a maximum
    returned, read by an output any other way (its log-sum, an unnormalized sum), or sums of different
    anchors, exponents, scales or rows (`S(x) / S(y)`, `s[:, None] / s[None, :]`) would read the stale
    anchor. A cast on a side holds its scale where it holds the side's values where the anchor lags (by
    `lag`, `_Anchored.holds`): a narrowing one of a walked sum would overflow there."""
    anchored = _Anchored(region, reductions, lag)

    def cancels(output: Term) -> bool:
        if not anchored.reads(output):
            return True
        quotient = terms.args_of(_laid_off(output), Term.binary)
        if quotient is None or terms.text(quotient[1]) != "div":
            return False
        numerator = anchored.side(quotient[0], denominator=False)
        return bool(numerator) and numerator == anchored.side(quotient[2], denominator=True)

    return all(cancels(output) for output in region.outputs if output is not None)


def _placed(found: collections.Counter | None, axes: Sequence[int | None]) -> collections.Counter | None:
    """`found` (`_Anchored.scale`'s), each exponential's axes moved by `axes` (each axis's place after)."""
    if found is None:
        return None
    return collections.Counter({(named, tuple(None if axis is None else axes[axis] for axis in held)): count
                                for (named, held), count in found.items()})


class _Anchored:
    """What a walk's terms read of its maxima (`_lag_cancels`): whether a term reads one (`reads`), and the
    scale a lagging anchor leaves on it (`scale`, `side`)."""

    def __init__(self, region: terms.Region, reductions: tuple[Term, ...], lag: float):
        self.region = region
        self.lag = lag
        self.maxima = {terms.key(term) for term in reductions if _role(term) == "max"}
        self.sums = {terms.key(term) for term in reductions if _role(term) != "max"}
        self.shapes = {terms.key(term): shape for term, shape in region.shapes}
        self.layouts = region.layouts
        self.held: dict[Hashable, bool] = {}
        self.scales: dict[Hashable, collections.Counter | None] = {}

    def reads(self, term: Term) -> bool:
        named = terms.key(term)
        if named not in self.held:
            self.held[named] = named in self.maxima or any(
                self.reads(argument) for argument in terms.arguments(term) if isinstance(argument, Term))
        return self.held[named]

    def zero(self, term: Term) -> bool:
        literal = terms.args_of(term, Term.literal)
        return literal is not None and not np.any(np.asarray(self.region.literals[terms.integer(literal[0])]))

    def moved(self, term: Term) -> tuple[Term, list[int | None] | None] | None:
        """A cast's or a layout's operand, with where each of its axes lands in `term` (`_axis_moves`; None
        where the layout moves one of more than one entry otherwise, or the cast holds not its operand's
        range scaled by the lag, `holds`); None for any other term."""
        if (converted := terms.args_of(term, Term.convert)) is not None:
            axes: list[int | None] = list(range(len(self.shapes[terms.key(term)])))
            return converted[0], axes if self.holds(converted[0], term) else None
        if (laid := terms.args_of(term, Term.shaped)) is None:
            return None
        operand, (moves,) = laid[0], self.moves(terms.integer(laid[2])) or ([],)
        before = self.shapes[terms.key(operand)]
        if len(moves) != len(before) or any(to is None and size != 1
                                            for to, size in zip(moves, before, strict=True)):
            return operand, None
        return operand, moves

    def holds(self, operand: Term, cast: Term) -> bool:
        """Whether `cast` holds every value `operand` takes where the anchor lags: to a float as wide (its
        largest value at least the operand's), or `operand` an anchored weight (`weighed`: at most 1 at the
        true maximum, at most the lag's powers past it where the anchor lags) cast to a float whose reach
        holds those powers. A walked sum, or any value made of one, is a whole walk's accumulation no tile
        bounds: a narrowing cast of it may overflow where the anchor lags (`s / s.astype(float16)`)."""
        source, target = (self.region.dtypes.get(terms.key(each)) for each in (operand, cast))
        if target is None or not jnp.issubdtype(target, jnp.floating):
            return False
        if source is not None and jnp.issubdtype(source, jnp.floating) and (
                jnp.finfo(target).max >= jnp.finfo(source).max):
            return True
        powers = self.weighed(_laid_off(operand))
        return powers is not None and math.ceil(powers) + 1 <= engine.reach_of(target)

    def weighed(self, term: Term) -> float | None:
        """The powers of two past 1 the anchored weight `term` reaches where the anchor lags: an exponential
        of a value less the maximum it is walked against along its own rows (`exp(x - max(x))`, the maximum
        floored at a literal or not: at most 1 at the true maximum), times a positive literal `c` or not,
        reaching `lag c` of the exponential's units past 1; None for any other term (`exp((x + 4) -
        max(x))` reaches past 1 at the true maximum)."""
        exponential = terms.args_of(term, Term.unary)
        if exponential is None or terms.text(exponential[1]) not in ("exp", "exp2"):
            return None
        argument, factor = _laid_off(exponential[0]), 1.0
        product = terms.args_of(argument, Term.binary)
        if product is not None and terms.text(product[1]) == "mul":
            scaled = [(self.positive(scale), other) for scale, other in ((product[2], product[0]),
                                                                         (product[0], product[2]))]
            found, other = next((each for each in scaled if each[0] is not None), (None, argument))
            if found is None:
                return None
            factor, argument = found, _laid_off(other)
        difference = terms.args_of(argument, Term.binary)
        if difference is None or terms.text(difference[1]) != "sub":
            return None
        value, anchor = difference[0], difference[2]
        axes: list[int | None] = list(range(len(self.shapes[terms.key(anchor)])))
        while (step := self.moved(anchor)) is not None and step[1] is not None:
            anchor, axes = step[0], [None if axis is None else axes[axis] for axis in step[1]]
        floored = terms.args_of(anchor, Term.binary)
        if floored is not None and terms.text(floored[1]) == "max":
            anchor = next((side for side, other in ((floored[0], floored[2]), (floored[2], floored[0]))
                           if terms.made_by(_laid_off(other)) == terms.ref(Term.literal)), None)
            if anchor is None:
                return None
        reduced = terms.args_of(anchor, Term.reduce)
        if (reduced is None or terms.key(anchor) not in self.maxima or terms.text(reduced[1]) != "max"
                or terms.key(reduced[0]) != terms.key(value)):
            return None
        summed = set(terms.integers(reduced[2]))
        if axes != [axis for axis in range(len(self.shapes[terms.key(value)])) if axis not in summed]:
            return None
        units = 1.0 if terms.text(exponential[1]) == "exp2" else math.log2(math.e)
        return self.lag * factor * units

    def positive(self, term: Term) -> float | None:
        """The largest value of `term`, a literal of positive values alone; None for any other term."""
        literal = terms.args_of(_laid_off(term), Term.literal)
        if literal is None:
            return None
        values = np.asarray(self.region.literals[terms.integer(literal[0])], np.float64)
        held = values.size and np.all(values > 0) and np.all(np.isfinite(values))
        return float(values.max()) if held else None

    def moves(self, index: int) -> tuple[list[int | None], ...] | None:
        primitive, params = self.region.params[index]
        return _axis_moves(primitive, params, self.layouts.get(index))

    def scale(self, term: Term) -> collections.Counter | None:
        """The exponentials of a maximum `term` carries as factors, each with where its axes lie in `term`
        (None where reduced), counted: the scale a lag leaves on each entry of it, where it reads the maxima
        through them alone; None where it reads one otherwise."""
        named = terms.key(term)
        if named in self.maxima:
            return None
        if not self.reads(term):
            return collections.Counter()
        if named not in self.scales:
            self.scales[named] = None
            self.scales[named] = self._scaled(term, named)
        return self.scales[named]

    def _scaled(self, term: Term, named: Hashable) -> collections.Counter | None:
        if (step := self.moved(term)) is not None:
            return None if step[1] is None else _placed(self.scale(step[0]), step[1])
        if (unary := terms.args_of(term, Term.unary)) is not None:
            # An exponential held to 0 at its bound (`exp(where(x < m, x - m, 0))`) holds that bound at every
            # entry, which a lagging anchor is not: its entries past the anchor would weigh 1.
            if (terms.text(unary[1]) not in ("exp", "exp2")
                    or terms.args_of(_laid_off(unary[0]), Term.select) is not None):
                return None
            return collections.Counter({(named, tuple(range(len(self.shapes[named])))): 1})
        if (binary := terms.args_of(term, Term.binary)) is not None:
            left, right = (None if self.reads(side) and self.shapes[terms.key(side)] != self.shapes[named]
                           else self.scale(side) for side in (binary[0], binary[2]))
            if left is None or right is None:
                return None
            alike = left if left == right else None
            return {"mul": left + right, "div": None if right else left, "add": alike,
                    "sub": alike}.get(terms.text(binary[1]))
        if (reduced := terms.args_of(term, Term.reduce)) is not None and terms.text(reduced[1]) == "sum":
            moves = self.moves(terms.integer(reduced[3]))
            return None if moves is None else _placed(self.scale(reduced[0]), moves[0])
        if (dotted := terms.args_of(term, Term.dot)) is not None:
            moves = self.moves(terms.integer(dotted[2]))
            if moves is None:
                return None
            left, right = (_placed(self.scale(side), moves[at]) for at, side in enumerate(dotted[:2]))
            return None if left is None or right is None else left + right
        return None

    def side(self, term: Term, *, denominator: bool) -> collections.Counter | None:
        """A quotient's side's scale as the quotient holds it: a walked sum past its casts and layouts, or the
        denominator's empty row's guard of one (`_guarded_total`)."""
        axes: list[int | None] = list(range(len(self.shapes[terms.key(term)])))
        while (step := self.moved(term)) is not None and step[1] is not None:
            term, axes = step[0], [None if axis is None else axes[axis] for axis in step[1]]
        if step is not None:
            return None
        if terms.key(term) not in self.sums:
            total = _guarded_total(term, self.sums, self.zero) if denominator else None
            if total is None:
                return None
            term = total
        return _placed(self.scale(term), axes)


def _emit_lag_facts(builder: ProgramBuilder, region: terms.Region, term: Term, lag: float | None) -> None:
    """Emits a walked maximum's `prompt` or `lagging` facts."""
    if lag is None:
        builder.emit_relation("prompt", term)
        return
    dtype = np.dtype(region.dtypes[terms.key(term)])
    region.literals.append(np.asarray(lag, dtype))
    index = len(region.literals) - 1
    literal = Term.literal(index)
    region.shaped(literal, ())
    builder.emit_set("lagging", (term,), index)
    builder.emit_set("shape", (literal,), shape_sexpr(()))
    builder.emit_set("dtype", (literal,), dtype.name)


def _register_local_opaques(session, builder: ProgramBuilder, region: terms.Region,
                            walking_sched: str) -> None:
    """Registers local, unwalked outputs of equations outside the language in program order."""
    for opaque in region.opaque:
        inputs = [term for term in opaque.inputs if term is not None]
        name = opaque.equation.primitive.name
        if any(_walked(session, builder, term) for term in inputs):
            raise Refused(f"{name}: an equation outside the language over a walked value")
        for term in inputs:
            h = builder.bind(term)
            if prog := builder.take_program():
                session.run(prog)
            if not (session.check(f"(local {h})") and session.check(f"(unwalked {h})")):
                raise Refused(f"{name}: an equation outside the language over a value a walked reduction gave")
        for index in opaque.outputs:
            leaf = Term.leaf(index)
            builder.emit_relation("local", leaf)
            builder.emit_relation("unwalked", leaf)
        if prog := builder.take_program():
            session.run(prog)
            session.run(walking_sched)


def _emit_lift_facts(session, builder: ProgramBuilder, region: terms.Region,
                     reductions: Sequence[Term]) -> None:
    """Emits each broadcast (`lifts`) a rescaled sum may need."""
    if not any(_role(reduction) == "max" for reduction in reductions):
        return
    anchors: dict[tuple[int, ...], None] = {}
    for term, extent in region.shapes:
        if len(extent) <= 1 and extent not in anchors:
            h = builder.handle_of(term)
            if h is not None and session.check(f"(anchor {h})"):
                anchors[extent] = None
    if not anchors:
        return
    lifted = set()
    for reduction in reductions:
        to = region.extents.get(terms.key(reduction))
        if to is None:
            continue
        for given in anchors:
            for at in ((-1,) if not given else tuple(axis for axis, extent in enumerate(to)
                                                      if extent == given[0])):
                if (given, tuple(to), at) in lifted:
                    continue
                lifted.add((given, tuple(to), at))
                dimensions = () if at < 0 else (at,)
                params = {"shape": tuple(to), "broadcast_dimensions": dimensions, "sharding": None}
                region.params.append((jax.lax.broadcast_in_dim_p, params))
                builder.emit_set("lifts", (shape_sexpr(given), shape_sexpr(to), at), len(region.params) - 1)


def _walked(session, builder: ProgramBuilder, term: Term) -> bool:
    """Whether a value has a walked axis (`walked`)."""
    h = builder.bind(term)
    if prog := builder.take_program():
        session.run(prog)
    return session.has_value(f"(walked {h})")


def _floors(session, builder: ProgramBuilder, region: terms.Region,
            reductions: Sequence[Term]) -> tuple[float | None, ...]:
    """Each walked maximum's floor where the declaration reads it only floored, `max(m, c)` at one finite
    literal value `c`."""
    places = {terms.key(reduction): index for index, reduction in enumerate(reductions)
              if _role(reduction) == "max"}
    if not places:
        return (None,) * len(reductions)
    floors: dict[int, float] = {}
    barred = {places[terms.key(term)] for term in region.outputs
              if term is not None and terms.key(term) in places}

    def literal_of(term: Term) -> float | None:
        if (args := terms.args_of(term, Term.literal)) is None:
            return None
        value = np.asarray(region.literals[terms.integer(args[0])])
        return value.item() if value.shape == () and np.isfinite(value) else None

    for term, _ in region.shapes:
        if (args := terms.args_of(term, terms.LANGUAGE_REFS)) is None:
            continue
        for child in (arg for arg in args if isinstance(arg, Term)):
            if (index := places.get(terms.key(child))) is None:
                continue
            binary = terms.args_of(term, Term.binary)
            floor = None
            if binary is not None and terms.text(binary[1]) == "max":
                other = binary[2] if terms.key(binary[0]) == terms.key(child) else binary[0]
                floor = literal_of(other)
            if floor is None or floors.setdefault(index, floor) != floor:
                barred.add(index)
    held = {index: floor for index, floor in floors.items() if index not in barred}
    classes = {floor: number for number, floor in enumerate(dict.fromkeys(held.values()))}
    for literal, value in enumerate(region.literals):
        value = np.asarray(value)
        if value.shape == () and value.item() in classes:
            builder.emit_set("floor_of", (Term.literal(literal),), classes[value.item()])
    for index, floor in held.items():
        for side in (0, 1):
            builder.emit_set("at_least", (Term.state(index, side),), classes[floor])
    if prog := builder.take_program():
        session.run(prog)
    return tuple(held.get(index) for index in range(len(reductions)))


def _reads_leaves(form: Term) -> set[int]:
    """The region's leaves `form` reads."""
    return {terms.integer(args[0]) for term in terms.subterms(form)
            if (args := terms.args_of(term, Term.leaf)) is not None}
