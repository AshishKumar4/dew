"""A chunk's forms split by extraction into the work a walk does for every chunk at once and the work its
carry does in sequence (docs/design/algebra.md §6.9, `split`).

Saturates and prices carried-state splits natively in Rust (`rime_algebra`, `carrying` + `carried`
rulesets, `PriceSchedule::Carry`) with zero Python e-graph rules or callbacks."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

import _rime
from dew._cache import ALGEBRA
from dew._rime.algebra import TypedJobBuilder
from dew.algebra import cost, engine, extract, forms, records, rules, setting, terms, walks
from dew.algebra.extract import Level
from dew.algebra.forms import Refused
from dew.algebra.terms import Term

CARRIED = rules.Rules(
    "carried",
    "reorders",
    "rs_carried",
    receipt="docs/design/algebra.md §6.9; tests/test_algebra_scan.py; measured on the recurrence flows' "
    "train and decode programs with it and without (GH200 and A100): every cell within its A/A",
)
"""The split's rules, owned by Rust `rime-algebra` (`carry_rulesets`), never among the engine's sets
(`rules.admitted`), which a receipt's arm may leave out (`program.ARMS`)."""


@dataclasses.dataclass(frozen=True, order=True)
class Priced:
    """A carried form's price, compared in order: its work that reads the state (once a chunk, in sequence),
    then the rest (every chunk's at once), each in seconds under XLA's schedule (`cost.fused`)."""

    sequential: cost.Seconds
    parallel: cost.Seconds

    def __add__(self, other: Priced) -> Priced:
        return Priced(self.sequential + other.sequential, self.parallel + other.parallel)

    def levels(self) -> tuple[Level, ...]:
        """The sequential work's levels, then the parallel's (`extract.Linear`)."""
        return self.sequential.levels() + self.parallel.levels()


class Split(NamedTuple):
    """A function of a carried state split (`split`): `prepare(*operands, issue=None)` the values its carry
    and its emitted outputs read that read no state, `carry(prepared, state, issue=None)` its carried
    outputs and `emit(prepared, state, issue=None)` its others."""

    prepare: Callable
    carry: Callable
    emit: Callable


def split(function: Callable, state, operands: Sequence, carried: Sequence[int], *,
          saturation: engine.Saturation, ranges: Mapping[int, float] | None = None,
          state_range: float | None = None) -> Split:
    """`function(state, *operands)`, a tuple of outputs, at `state`'s and `operands`' shapes and dtypes, split
    by extraction: its outputs at `carried` the carry's, its others emitted, the operands' magnitudes bounded
    by `ranges` and the state's by `state_range`. Refused (`Refused`) where an equation outside the language
    reads the state."""
    with jax.disable_jit():
        closed = jax.make_jaxpr(forms.inlined(function))(state, *operands)
    declared = {1 + index: bound for index, bound in (ranges or {}).items()}
    region = terms.region(closed, declared if state_range is None else {**declared, 0: state_range})
    first = len(closed.jaxpr.constvars)
    reading = {first}
    for opaque in region.opaque:
        if any(term is not None and _reads(term, reading) for term in opaque.inputs):
            raise Refused(f"{opaque.equation.primitive.name}: an equation outside the language reads the "
                          "carried state")
    outputs = list(region.outputs)
    if any(output is None for output in outputs):
        raise Refused("a literal output of a carried function")
    roots = [term for term in outputs if term is not None]
    emitted_indices = [index for index in range(len(roots)) if index not in carried]
    target = setting.target()
    schedule = cost.fused(target)
    checked = ALGEBRA.value.checked

    began = time.perf_counter()
    builder = TypedJobBuilder()
    engine.emit_region(builder, region, include_summed=False)
    _emit_carry_products(builder, region)
    carry_roots = tuple(roots[index] for index in carried)
    emit_roots = tuple(roots[index] for index in emitted_indices)
    sequential = Term.bundle(carry_roots)
    others = Term.bundle(emit_roots)
    builder.emit_set("reads", (Term.leaf(first),), 1)
    builder.emit_root("carry", sequential)
    builder.emit_root("emit", others)
    nodes, seeds, root_bindings = builder.build()

    leaves_payload, params_payload = cost.region_payload(region, target)
    literals_contract, carry_expected = cost.region_contract(region, roots=carry_roots)
    _, emit_expected = cost.region_contract(region, roots=emit_roots)
    step_rulesets = ["carried"] if rules.admits(CARRIED) else []
    writable_dir, fallback_dirs = extract.verdict_cache_dirs()
    extracted_multi = _rime.native_algebra_saturate_and_extract_multi(
        nodes,
        seeds,
        root_bindings,
        region.equations,
        region.depth,
        ["facts", "carrying"],
        step_rulesets,
        [
            {
                "root_name": "carry",
                "target": target,
                "schedule": "carry",
                "leaves": leaves_payload,
                "params": params_payload,
                "literals": literals_contract,
                "expected_roots": carry_expected,
                "exact": False,
                "checked": checked,
            },
            {
                "root_name": "emit",
                "target": target,
                "schedule": "fused",
                "leaves": leaves_payload,
                "params": params_payload,
                "literals": literals_contract,
                "expected_roots": emit_expected,
                "exact": False,
                "checked": checked,
            },
        ],
        growth=saturation.growth,
        iter_depth=saturation.depth,
        oracle_options=list(ALGEBRA.value.oracle),
        verdict_writable_dir=writable_dir,
        verdict_fallback_dirs=fallback_dirs,
    )
    carry_out, emit_out = extracted_multi["extractions"]
    carry_bundle, _, par_work, seq_work, _ = extract.resolve_native_outcome(carry_out)
    emit_bundle, _, _, _, _ = extract.resolve_native_outcome(emit_out)
    carry_forms = engine.extract_bundle_forms(carry_bundle)
    emit_forms = engine.extract_bundle_forms(emit_bundle)
    carried_price = Priced(cost.Seconds(seq_work, schedule), cost.Seconds(par_work, schedule))
    after = carried_price.sequential.value + carried_price.parallel.value
    records.record_rewrite(engine.report_from_rust(extracted_multi["report"], began, after=after))

    return _build_split_callables(region, list(closed.consts), first, reading, carry_forms, emit_forms)


def _build_split_callables(
    region: terms.Region,
    consts: list,
    first: int,
    reading: set[int],
    carry_forms: list[Term],
    emit_forms: list[Term],
) -> Split:
    """Builds the `(prepare, carry, emit)` callables from extracted carry and emit forms."""
    prepared = list({terms.key(term): term for form in (*carry_forms, *emit_forms)
                     for term in _free(form, reading)}.values())
    emitted = {terms.key(term) for form in emit_forms for term in _free(form, reading)}

    def operand(term: Term) -> bool:
        return terms.args_of(term, Term.leaf) is not None

    def prepare(*values, issue=None):
        leaves = [*consts, None, *values]

        def evaluated(term: Term):
            role = EMIT_ROLES[1] if terms.key(term) in emitted else CARRY_ROLES[1]

            def named(left: Term, right: Term) -> str:
                return "scores" if role == EMIT_ROLES[1] and operand(left) and operand(right) else role

            naming = None if issue is None else named
            return walks.evaluator(region, leaves, {}, product=issue, named=naming)(term)

        return tuple(evaluated(term) for term in prepared)

    state_key = terms.key(Term.leaf(first))

    def reading_forms(chosen: list[Term], roles: tuple[str, str]) -> Callable:
        def named(left: Term, right: Term) -> str:
            return roles[0] if state_key in (terms.key(left), terms.key(right)) else roles[1]

        def run(given: tuple, h, issue=None) -> tuple:
            known = {terms.key(term): value for term, value in zip(prepared, given, strict=True)}
            leaves = [*([None] * first), h]
            value = walks.evaluator(region, leaves, known, product=issue,
                                    named=None if issue is None else named)
            return tuple(value(form) for form in chosen)

        return run

    return Split(prepare, reading_forms(carry_forms, CARRY_ROLES), reading_forms(emit_forms, EMIT_ROLES))


CARRY_ROLES = ("correct", "carry")
"""The roles of a carry's products (`Split.carry`'s `issue`): the state's own (the correction `w S`), and
every other (the write `Kᵀ (u - w S)`)."""

EMIT_ROLES = ("readout_memory", "readout_local")
"""The roles of the emitted outputs' products (`Split.emit`'s `issue`): the state's own (`Q S`), and every
other (the chunk's scores against its corrected values)."""


def _emit_carry_products(builder: TypedJobBuilder, region: terms.Region) -> None:
    """For each plain `x^T @ y` of `region`, emits `plain_of` and `swap_of` plus the plain product's facts."""
    plain = (((1,), (0,)), ((), ()))
    transposed = (((0,), (0,)), ((), ()))
    for term, _ in region.shapes:
        if (args := terms.args_of(term, Term.dot)) is None:
            continue
        index = terms.integer(args[2])
        primitive, params = region.params[index]
        if jax.tree.map(int, params["dimension_numbers"]) != transposed:
            continue
        slack = terms.product_slack(region, index)
        left, right = (region.dtypes.get(terms.key(operand)) for operand in args[:2])
        wanted = params.get("preferred_element_type")
        operands = {left, right}
        is_plain = len(operands) == 1 and (wanted is None or operands == {jnp.dtype(wanted)})
        if slack is None or not is_plain:
            continue
        made = region.interned(primitive, {**params, "dimension_numbers": plain}, region.products.get(index),
                               layout=(2, 2))
        swapped = region.interned(jax.lax.transpose_p, {"permutation": (1, 0)})
        builder.emit_relation("plain", made)
        builder.emit_set("matrix_product", (made,), 1)
        builder.emit_set("mode_power", (made,), slack)
        builder.emit_set("plain_of", (index,), made)
        builder.emit_set("swap_of", (index,), swapped)


def _reads(term: Term, reading: set[int]) -> bool:
    """Whether `term` reads one of the `reading` leaves."""
    return any((args := terms.args_of(sub, Term.leaf)) is not None and terms.integer(args[0])
               in reading for sub in terms.subterms(term))


def _free(form: Term, reading: set[int]) -> list[Term]:
    """`form`'s largest terms that read none of the `reading` leaves, but its literals, in its order."""
    operands: dict[Hashable, list[Term]] = {}
    reads_map: dict[Hashable, bool] = {}
    pending: list[tuple[Term, bool]] = [(form, False)]
    while pending:
        term, ready = pending.pop()
        named = terms.key(term)
        if ready:
            leaf = terms.args_of(term, Term.leaf)
            reads_map[named] = (leaf is not None and terms.integer(leaf[0]) in reading) or any(
                reads_map[terms.key(operand)] for operand in operands[named])
            continue
        if named in operands:
            continue
        operands[named] = [arg for arg in terms.args_of(term, terms.LANGUAGE_REFS) or ()
                           if isinstance(arg, Term)]
        pending.append((term, True))
        pending.extend((operand, False) for operand in operands[named])
    found: dict[Hashable, Term] = {}
    walked, below = set(), [form]
    while below:
        term = below.pop()
        if (named := terms.key(term)) in walked:
            continue
        walked.add(named)
        if reads_map[named]:
            below.extend(reversed(operands[named]))
        elif terms.args_of(term, Term.literal) is None:
            found.setdefault(named, term)
    return list(found.values())
