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
import logging
import math
import numbers
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax.extend import core as jcore

from dew import _cache, _keys
from dew._cache import ALGEBRA, unintercepted
from dew._facts import Facts, recording, replay
from dew._rime import cost, pricing, terms
from dew._rime.algebra import TypedJobBuilder, func_id, iter_subterms, rel_id
from dew._rime.algebra_proofs import dtype_name_and_bytes
from dew._rime.terms import Term
from dew.algebra import derive_moments, engine, extract, rules, stored
from dew.algebra.forms import Refused, inlined
from dew.nn.kernels.targets import GpuTarget
from dew.telemetry import derivations

if TYPE_CHECKING:
    from rime._rime import NativeDerivationPlanDict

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

    rescaled: bool
    moments: bool


def _schedule_for(region: terms.Region, *, rescaled: bool) -> _DerivationPlan:
    """Select base or moment-extended Rust derivation rulesets once from `derive_moments.may_have_moments`."""
    return _DerivationPlan(rescaled=rescaled, moments=derive_moments.may_have_moments(region))


def _flush(session: _rime.RimeNativeSession, builder: TypedJobBuilder) -> None:
    if builder.has_pending():
        session.ingest_delta(*builder.take_delta())


_REDUCE = terms.ref(Term.reduce)
_DOT = terms.ref(Term.dot)
_READINGS = frozenset(map(terms.ref, (Term.stepped, Term.merged, Term.finished, Term.held)))
"""The derivation's readings by constructor (`terms.made_by`): a form that keeps one is no form."""


def _walked_reductions(
    session: _rime.RimeNativeSession, builder: TypedJobBuilder, region: terms.Region
) -> tuple[Term, ...]:
    """Walked `sum`/`max` reductions and walked-contracting products in `region`, in program order."""
    summed_rel = rel_id("summed")
    peaked_rel = rel_id("peaked")
    found = []
    seen: set[Hashable] = set()
    for term, _ in region.shapes:
        made = terms.made_by(term)
        if made == _DOT:
            named = terms.key(term)
            handle = builder.handle_of(term)
            if named not in seen and handle is not None and session.check_rel(summed_rel, [handle]):
                seen.add(named)
                found.append(term)
        elif made == _REDUCE:
            named = terms.key(term)
            if named in seen:
                continue
            args = terms.args_of(term, Term.reduce)
            monoid = None if args is None else terms.text(args[1])
            h = builder.handle_of(term)
            if h is not None and ((monoid == "sum" and session.check_rel(summed_rel, [h]))
                                  or (monoid == "max" and session.check_rel(peaked_rel, [h]))):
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
    return shaped.key, tuple(tuple(None if value is None else _keys.parameter_key(value)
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
        derivations.record_stored("unstorable")
        return made, None
    return made, stored.stored(name, made.region, *tile.traced, _encoded(made))


def _derived_afresh(tile: _Tile, admitted: tuple[rules.Rules, ...]) -> _Forms:
    """Open a fresh native Rust `RimeNativeSession` and saturate the tile."""
    plan = _schedule_for(tile.region, rescaled=tile.declaration.rescale is not None)
    with _rime.RimeNativeSession() as session:
        return _derived_on(session, tile, admitted, plan)


def _unpack_held_forms(
    planned: NativeDerivationPlanDict,
    held_forms: Sequence[Term],
    reduction_count: int,
) -> tuple[
    tuple[tuple[Term | None, Term, Term] | None, ...],
    tuple[tuple[Term, Term, Term] | None, ...],
    tuple[tuple[Term, Term] | None, ...],
]:
    accumulating = set(planned["accumulating"])
    adding = set(planned["adding"])
    rescaling = set(planned["rescaling"])
    merging = set(planned["merging"])
    held = iter(held_forms)
    accumulated: list[tuple[Term | None, Term, Term] | None] = []
    added: list[tuple[Term, Term, Term] | None] = []
    for index in range(reduction_count):
        if index in accumulating:
            accumulated.append(((next(held) if index in rescaling else None), next(held), next(held)))
            added.append(None)
        elif index in adding:
            accumulated.append(None)
            added.append((next(held), next(held), next(held)))
        else:
            accumulated.append(None)
            added.append(None)
    merged = tuple(
        (next(held), next(held)) if index in merging else None for index in range(reduction_count)
    )
    return tuple(accumulated), tuple(added), merged


def _derived_on(
    session: _rime.RimeNativeSession,
    tile: _Tile,
    admitted: tuple[rules.Rules, ...],
    plan: _DerivationPlan,
) -> _Forms:
    region, closed, names, walked_axes = tile.region, tile.closed, tile.names, tile.walked_axes
    builder = TypedJobBuilder()
    _register(session, builder, region, closed, names, walked_axes, moments=plan.moments)

    session.run_walking_closure(plan.rescaled, plan.moments)
    _register_local_opaques(session, builder, region, plan)
    session.run_plain_walked()
    reductions = _walked_reductions(session, builder, region)
    if tile.declaration.lag is not None and not _lag_cancels(region, reductions, tile.declaration.lag):
        raise Refused(
            f"a walk lagging its maximum by {tile.declaration.lag} returns that maximum, or reads "
            "it in an output other than a quotient of two of its walked sums, which its lagging "
            "anchor leaves stale"
        )
    _register_reduction_slots(
        session, builder, region, reductions, moments=plan.moments, lag=tile.declaration.lag
    )
    outputs = list(region.outputs)
    along = [term is not None and _walked(session, builder, term) for term in outputs]
    local_rel = rel_id("local")
    for term, is_along in zip(outputs, along, strict=True):
        if is_along and term is not None:
            handle = builder.bind(term)
            _flush(session, builder)
            if not session.check_rel(local_rel, [handle]):
                raise Refused("an output along the walked axis reads a walked reduction: no tile holds it")

    step_terms = [state.stepped() for state in reductions]
    merge_terms = [state.merged() for state in reductions]
    roots = [
        *step_terms,
        *merge_terms,
        *(term.finished() for term, is_along in zip(outputs, along, strict=True)
          if term is not None and not is_along),
    ]
    root_handles = [builder.bind(root) for root in roots]
    step_handles = [builder.bind(term) for term in step_terms]
    merge_handles = [builder.bind(term) for term in merge_terms]
    _flush(session, builder)

    schedule = cost.walk(tile.target)
    floors = _floors(session, builder, region, reductions)
    leaves_payload, params_payload = cost.region_payload(region, tile.target)
    primary_root_terms = [
        *reductions,
        *reductions,
        *(term for term, is_along in zip(outputs, along, strict=True)
          if term is not None and not is_along),
    ]
    literals_contract, expected_roots = cost.region_contract(region, roots=primary_root_terms)
    states_contract = cost.region_states(region, reductions)
    checked = ALGEBRA.value.checked
    builtin, extra = engine.split_native_rulesets(admitted)
    writable_dir, fallback_dirs = extract.verdict_cache_dirs()
    planned = session.run_derivation_plan(
        plan.rescaled, plan.rescaled, plan.moments,
        builtin,
        region.equations, region.depth, root_handles, step_handles, merge_handles,
        tile.target, leaves_payload, params_payload,
        extra_rulesets=extra,
        growth=tile.saturation.growth, iter_depth=tile.saturation.depth,
        exact=tile.declaration.exact, checked=checked, literals=literals_contract,
        expected_roots=expected_roots,
        states=states_contract, rescaled_ops=sorted(tile.rescaled),
        oracle_options=list(ALGEBRA.value.oracle),
        verdict_writable_dir=writable_dir,
        verdict_fallback_dirs=fallback_dirs,
    )
    chosen_bundle, _, total_work, _, total_extra = extract.resolve_native_outcome(
        planned["extraction"]
    )
    chosen = engine.extract_bundle_forms(chosen_bundle)
    after = cost.Seconds(total_work, schedule, total_extra)

    accumulated, added, merged = _unpack_held_forms(planned, chosen[len(roots):], len(reductions))
    chosen = chosen[:len(roots)]
    if not math.isfinite(after.value):
        unwritten = next(
            root
            for root, form in zip(roots, chosen, strict=True)
            if any(terms.made_by(term) in _READINGS for term in terms.subterms(form))
        )
        raise Refused(
            f"no rule writes {unwritten} in the language: a walked reduction read other than by a "
            "monoid or a decoupled exponent"
        )
    report = engine.report_from_rust(planned["report"], tile.began, after=after.value)
    count = len(reductions)
    steps, merges, finished = chosen[:count], chosen[count:2 * count], iter(chosen[2 * count:])
    finishes = tuple(
        None if term is None or is_along else next(finished)
        for term, is_along in zip(outputs, along, strict=True)
    )
    walked_leaves = _walked_leaves(closed, names, walked_axes)
    if (unread := _unread(finishes, merges, walked_leaves)) is not None:
        raise Refused(unread)
    return _Forms(
        region, reductions, tuple(steps), tuple(merges), finishes, tuple(along), tuple(outputs),
        walked_leaves, tuple(closed.consts), report, accumulated, added, merged, floors,
    )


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
    (`pricing.reduced`, `pricing.contracted`, the facts' own); every other value its own.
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
    coarse = [(pricing.reduced(region, term), pricing.contracted(region, term)) for term, _ in region.shapes]
    held = list(sizes)
    summed = _summed(region)
    outside = [(each.equation.primitive.name, each.equation.params) for each in region.opaque]
    stated = _keys.plain_key((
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
    fact a derivation states reads (a sum's or a contraction's length, `pricing.reduced`,
    `pricing.contracted`, and `rules.log2_of` of a sum's or a contraction's axis, as a rule's new sum or
    product sums along one of them), every other extent read by a rule only as itself (equal to another or
    not)."""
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
            _log.info("a class's canonical sizes do not trace, derived at its own: %s", str(untraced))
            return None
        there = dataclasses.replace(tile, shapes=shapes, closed=closed, region=region, began=began, facts={})
        traced_there = _shape_of(there, parts)
        if traced_there is None or traced_there.key != shaped.key or traced_there.sizes != sizes:
            return None
    made, record = _held(there, admitted)
    if there is tile:
        own.append(made)
    else:
        derivations.record_rewrite(made.report)
    if record is not None:
        return record
    try:
        return stored.record_of(made.region, *there.traced, _encoded(made))
    except stored.Unstated as unstated:
        _log.info("a class's forms not bound past its canonical sizes: %s", str(unstated))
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
            _log.info("a class's tables not held to a derivation's: %s", str(unstated))
            return
    bound = [stored.encoded_parameter(primitive, _resized(values, back))
             for primitive, values in map(stored.parameter, record["params"])]
    if (fresh["params"], fresh["literals"]) != (bound, record["literals"]):
        raise Diverged(f"a class's tables at {tile.shapes} are not a derivation's there")


def _register_reduction_slots(
    session: _rime.RimeNativeSession,
    builder: TypedJobBuilder,
    region: terms.Region,
    reductions: tuple[Term, ...],
    *,
    moments: bool = True,
    lag: float | None = None,
) -> None:
    """Assign each walked reduction its state slot, retype, state shapes and broadcast layouts, and the moment
    rules' resources where a walked sum reads the walk beyond its tile (a central moment)."""
    for index, term in enumerate(reductions):
        builder.emit_set("slot", (term,), index)
        region.params.append((jax.lax.convert_element_type_p, {
            "new_dtype": region.dtypes[terms.key(term)], "weak_type": False, "sharding": None}))
        builder.emit_set("retype", (index,), len(region.params) - 1)
        extent = tuple(region.shape(term))
        for side in (0, 1):
            builder.emit_set("shape", (Term.state(index, side),), extent)
        if _role(term) == "max":
            _emit_lag_facts(builder, region, term, lag)
    _flush(session, builder)
    _emit_lift_facts(session, builder, region, reductions)
    _flush(session, builder)
    summed_rel = rel_id("summed")
    local_of_rel = rel_id("local_of")
    anchored_func = func_id("anchored")
    if moments and any(
        (h := builder.handle_of(reduction)) is not None
        and session.check_rel(summed_rel, [h])
        and not session.check_rel(local_of_rel, [h])
        and not session.has_func(anchored_func, [h])
        for reduction in reductions
    ):
        derive_moments.register_moment_resources(session, builder, region, reductions)


def _axis_moves(primitive, params: Mapping, layout: tuple | None) -> tuple[list[int | None], ...] | None:
    """Delegates axis-movement computation exclusively to Rust `rime_algebra::lag::axis_moves`."""
    declared = terms.OPERATIONS.get(primitive)
    kind = None if declared is None else declared.kind
    dot_dims = params.get("dimension_numbers") if kind == "product" else None
    moves = _rime.algebra_axis_moves(
        str(primitive.name),
        kind=kind,
        broadcast_dimensions=(
            [int(axis) for axis in params["broadcast_dimensions"]]
            if primitive is jax.lax.broadcast_in_dim_p
            else None
        ),
        permutation=(
            [int(axis) for axis in params["permutation"]]
            if primitive is jax.lax.transpose_p
            else None
        ),
        squeeze_dimensions=(
            [int(axis) for axis in params["dimensions"]]
            if primitive is jax.lax.squeeze_p
            else None
        ),
        reshape_new_sizes=(
            [int(size) for size in params["new_sizes"]]
            if primitive is jax.lax.reshape_p
            else None
        ),
        reshape_dimensions=(
            [int(axis) for axis in params["dimensions"]]
            if primitive is jax.lax.reshape_p and params.get("dimensions") is not None
            else None
        ),
        reduce_axes=[int(axis) for axis in params["axes"]] if kind == "reduction" else None,
        dot_lhs_contracted=[int(axis) for axis in dot_dims[0][0]] if dot_dims is not None else None,
        dot_rhs_contracted=[int(axis) for axis in dot_dims[0][1]] if dot_dims is not None else None,
        dot_lhs_batch=[int(axis) for axis in dot_dims[1][0]] if dot_dims is not None else None,
        dot_rhs_batch=[int(axis) for axis in dot_dims[1][1]] if dot_dims is not None else None,
        layout=None if layout is None else [int(val) for val in layout],
    )
    return None if moves is None else tuple(moves)


def _emit_param_move_facts(builder: TypedJobBuilder, region: terms.Region) -> None:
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


def _register(
    session: _rime.RimeNativeSession,
    builder: TypedJobBuilder,
    region: terms.Region,
    closed,
    names,
    walked_axes,
    *,
    moments: bool = True,
) -> None:
    """Emits all region and derivation walking facts into `builder` and ingests them into `session`."""
    pricing.emit_region(builder, region, include_summed=False)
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
        if not _keys.typed_key(value):
            literal_array = np.asarray(value)
            if literal_array.dtype != jax.dtypes.float0 and np.all(literal_array == 0):
                builder.emit_relation("zero", literal)
    if moments:
        derive_moments.emit_moment_facts(builder, region)
    _flush(session, builder)


def _emit_least_facts(builder: TypedJobBuilder, region: terms.Region) -> None:
    """Emits each floating value's dtype's least finite value (`least_anchor`)."""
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
            builder.emit_set("shape", (literal,), ())
        builder.emit_set("least_anchor", (term,), floors[dtype])


def _lag_cancels(region: terms.Region, reductions: tuple[Term, ...], lag: float) -> bool:
    """Lowers `region` metadata iteratively and delegates `Reduction.lag` legality to `rime_algebra::lag`."""
    shapes = {terms.key(term): [int(dim) for dim in shape] for term, shape in region.shapes}
    ids: dict[Hashable, int] = {}
    nodes: list[dict[str, object]] = []

    raw_outputs = [out for out in region.outputs if out is not None]
    raw_maxima = [term for term in reductions if _role(term) == "max"]
    raw_sums = [term for term in reductions if _role(term) != "max"]
    for term in iter_subterms([*raw_outputs, *raw_maxima, *raw_sums]):
        named = terms.key(term)
        if named in ids:
            continue
        children: list[int] = []
        text_arg: str | None = None
        int_arg: int | None = None
        int_vec_arg: list[int] = []
        for arg in terms.arguments(term):
            if isinstance(arg, Term):
                children.append(ids[terms.key(arg)])
            elif isinstance(arg, str):
                text_arg = arg
            elif isinstance(arg, int) and not isinstance(arg, bool):
                int_arg = arg
            elif isinstance(arg, tuple):
                axes = [axis for axis in arg if isinstance(axis, int) and not isinstance(axis, bool)]
                if len(axes) == len(arg):
                    int_vec_arg = axes
        dtype = region.dtypes.get(named)
        ids[named] = len(nodes)
        nodes.append({
            "op": term.op,
            "children": children,
            "text_arg": text_arg,
            "int_arg": int_arg,
            "int_vec_arg": int_vec_arg,
            "shape": shapes.get(named, []),
            "dtype": None if dtype is None else dtype_name_and_bytes(dtype)[0],
        })

    outputs = [ids[terms.key(out)] for out in raw_outputs]
    maxima = [ids[terms.key(term)] for term in raw_maxima]
    sums = [ids[terms.key(term)] for term in raw_sums]
    literals: list[tuple[bool, float | None]] = []
    for raw in region.literals:
        if _keys.typed_key(raw):
            literals.append((False, None))
            continue
        literal_values = np.asarray(raw)
        is_float0 = literal_values.dtype == jax.dtypes.float0
        all_zero = False if is_float0 else not bool(np.any(literal_values))
        pos_max: float | None = None
        is_nonreal = is_float0 or jnp.issubdtype(literal_values.dtype, jnp.complexfloating)
        if literal_values.size and not is_nonreal:
            numeric = literal_values.astype(np.float64)
            if bool(np.all(numeric > 0)) and bool(np.all(np.isfinite(numeric))):
                pos_max = float(numeric.max())
        literals.append((all_zero, pos_max))
    param_moves = [
        None if (mv := _axis_moves(prim, params, region.layouts.get(idx))) is None else list(mv)
        for idx, (prim, params) in enumerate(region.params)
    ]
    return bool(_rime.algebra_lag_cancels(nodes, literals, param_moves, outputs, maxima, sums, float(lag)))


def _emit_lag_facts(builder: TypedJobBuilder, region: terms.Region, term: Term, lag: float | None) -> None:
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
    builder.emit_set("shape", (literal,), ())
    builder.emit_set("dtype", (literal,), dtype.name)


def _register_local_opaques(
    session: _rime.RimeNativeSession,
    builder: TypedJobBuilder,
    region: terms.Region,
    plan: _DerivationPlan,
) -> None:
    """Registers local, unwalked outputs of equations outside the language in program order."""
    local_rel = rel_id("local")
    unwalked_rel = rel_id("unwalked")
    for opaque in region.opaque:
        inputs = [term for term in opaque.inputs if term is not None]
        name = opaque.equation.primitive.name
        if any(_walked(session, builder, term) for term in inputs):
            raise Refused(f"{name}: an equation outside the language over a walked value")
        for term in inputs:
            h = builder.bind(term)
            _flush(session, builder)
            if not (session.check_rel(local_rel, [h]) and session.check_rel(unwalked_rel, [h])):
                raise Refused(
                    f"{name}: an equation outside the language over a value a walked reduction gave"
                )
        for index in opaque.outputs:
            leaf = Term.leaf(index)
            builder.emit_relation("local", leaf)
            builder.emit_relation("unwalked", leaf)
        if builder.has_pending():
            _flush(session, builder)
            session.run_walking_closure(plan.rescaled, plan.moments)


def _emit_lift_facts(
    session: _rime.RimeNativeSession,
    builder: TypedJobBuilder,
    region: terms.Region,
    reductions: Sequence[Term],
) -> None:
    """Emits each broadcast (`lifts`) a rescaled sum may need."""
    if not any(_role(reduction) == "max" for reduction in reductions):
        return
    anchor_rel = rel_id("anchor")
    anchors: dict[tuple[int, ...], None] = {}
    for term, extent in region.shapes:
        if len(extent) <= 1 and extent not in anchors:
            h = builder.handle_of(term)
            if h is not None and session.check_rel(anchor_rel, [h]):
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
                builder.emit_set("lifts", (given, tuple(to), at), len(region.params) - 1)


def _walked(session: _rime.RimeNativeSession, builder: TypedJobBuilder, term: Term) -> bool:
    """Whether a value has a walked axis (`walked`)."""
    h = builder.bind(term)
    _flush(session, builder)
    return session.has_func(func_id("walked"), [h])


def _floors(
    session: _rime.RimeNativeSession,
    builder: TypedJobBuilder,
    region: terms.Region,
    reductions: Sequence[Term],
) -> tuple[float | None, ...]:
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
        raw = region.literals[terms.integer(args[0])]
        if _keys.typed_key(raw):
            return None
        value = np.asarray(raw)
        if value.dtype == jax.dtypes.float0 or jnp.issubdtype(value.dtype, jnp.complexfloating):
            return None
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
    for literal, raw in enumerate(region.literals):
        if _keys.typed_key(raw):
            continue
        value = np.asarray(raw)
        if value.dtype == jax.dtypes.float0 or jnp.issubdtype(value.dtype, jnp.complexfloating):
            continue
        if value.shape == () and value.item() in classes:
            builder.emit_set("floor_of", (Term.literal(literal),), classes[value.item()])
    for index, floor in held.items():
        for side in (0, 1):
            builder.emit_set("at_least", (Term.state(index, side),), classes[floor])
    _flush(session, builder)
    return tuple(held.get(index) for index in range(len(reductions)))


def _reads_leaves(form: Term) -> set[int]:
    """The region's leaves `form` reads."""
    return {terms.integer(args[0]) for term in terms.subterms(form)
            if (args := terms.args_of(term, Term.leaf)) is not None}
