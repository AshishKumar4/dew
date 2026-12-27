"""A chunk's forms split by extraction into the work a walk does for every chunk at once and the work its
carry does in sequence (docs/design/algebra.md §6.9, `split`).

Saturates and prices carried-state splits natively in Rust (`rime_algebra`, `carrying` + `carried`
rulesets, `PriceSchedule::Carry`) with zero Python e-graph rules or callbacks: the carried split's set
(`CARRIED`) is the one a derivation of Dew's names to Rime's e-graph, which a timing arm may leave out
(`left_out`)."""

from __future__ import annotations

import contextlib
import dataclasses
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import rime as _rime

from dew._cache import ALGEBRA
from dew._rime import cost, pricing, terms
from dew._rime.algebra import TypedJobBuilder, iter_subterms
from dew._rime.terms import Term
from dew.algebra import engine, extract, forms, walks
from dew.algebra.forms import Refused
from dew.nn.kernels import setting
from dew.telemetry import derivations


CARRIED = "carried"
"""The carried split's rule set, Rust `rime-algebra`'s (`carry_rulesets`), its steps' (`split`)."""


@contextlib.contextmanager
def left_out() -> Iterator[None]:
    """Within the block, every carried split without its rule set (`CARRIED`, `Passes.carried`): a timing
    arm's "without carried"."""
    with ALGEBRA(dataclasses.replace(ALGEBRA.value, carried=False)):
        yield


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
    state_term = Term.leaf(first)
    for opaque in region.opaque:
        if any(state_term in terms.subterms(term) for term in opaque.inputs if term is not None):
            raise Refused(f"{opaque.equation.primitive.name}: an equation outside the language reads the "
                          "carried state")
    outputs = list(region.outputs)
    if any(output is None for output in outputs):
        raise Refused("a literal output of a carried function")
    roots = [term for term in outputs if term is not None]
    emitted_indices = [index for index in range(len(roots)) if index not in carried]
    target = setting.target()
    checked = ALGEBRA.value.checked

    began = time.perf_counter()
    builder = TypedJobBuilder()
    pricing.emit_region(builder, region, include_summed=False)
    _emit_carry_products(builder, region)
    carry_roots = tuple(roots[index] for index in carried)
    emit_roots = tuple(roots[index] for index in emitted_indices)
    sequential = Term.bundle(carry_roots)
    others = Term.bundle(emit_roots)
    builder.emit_set("reads", (state_term,), 1)
    builder.emit_root("carry", sequential)
    builder.emit_root("emit", others)
    nodes, seeds, root_bindings = builder.build()

    leaves_payload, params_payload = cost.region_payload(region, target)
    literals_contract, carry_expected = cost.region_contract(region, roots=carry_roots)
    _, emit_expected = cost.region_contract(region, roots=emit_roots)
    step_rulesets = [CARRIED] if ALGEBRA.value.carried else []
    extracted_multi = _rime.native_algebra_saturate_and_extract_multi(
        nodes,
        seeds,
        root_bindings,
        region.equations,
        region.depth,
        ["facts", "carrying"],
        step_rulesets,
        target,
        leaves_payload,
        params_payload,
        [
            {
                "root_name": "carry",
                "schedule": "carry",
                "expected_roots": carry_expected,
                "exact": False,
                "checked": checked,
            },
            {
                "root_name": "emit",
                "schedule": "fused",
                "expected_roots": emit_expected,
                "exact": False,
                "checked": checked,
            },
        ],
        literals=literals_contract,
        growth=saturation.growth,
        iter_depth=saturation.depth,
        **extract.oracle_inputs(),
    )
    carry_out, emit_out = extracted_multi["extractions"]
    carry_bundle, levels, *_ = extract.resolve_native_outcome(carry_out)
    emit_bundle, *_ = extract.resolve_native_outcome(emit_out)
    carry_forms = engine.extract_bundle_forms(carry_bundle)
    emit_forms = engine.extract_bundle_forms(emit_bundle)
    # PriceSchedule::Carry gives the seconds and tiebreak for the sequential and parallel work.
    sequential, _, parallel, _ = levels
    after = sequential["valued"] + parallel["valued"]
    derivations.record_rewrite(engine.report_from_rust(extracted_multi["report"], began, after=after))

    return _build_split_callables(region, list(closed.consts), state_term, carry_forms, emit_forms)


def _build_split_callables(
    region: terms.Region,
    consts: list,
    state: Term,
    carry_forms: list[Term],
    emit_forms: list[Term],
) -> Split:
    """Builds the `(prepare, carry, emit)` callables from extracted carry and emit forms."""
    roots = (*carry_forms, *emit_forms)
    reads = {state}
    for term in iter_subterms(roots):
        if isinstance(term, Term) and any(arg in reads for arg in term.args if isinstance(arg, Term)):
            reads.add(term)

    def independent(forms: Sequence[Term]) -> dict[Term, None]:
        # Stop at each largest state-free operand. Keep the caller's order across roots.
        found = {}
        seen = set()
        pending = list(reversed(forms))
        while pending:
            term = pending.pop()
            if term in seen:
                continue
            seen.add(term)
            if term in reads:
                pending.extend(arg for arg in reversed(term.args) if isinstance(arg, Term))
            elif term.op != terms.ref(Term.literal):
                found[term] = None
        return found

    emitted = independent(emit_forms)
    prepared = tuple(independent(carry_forms) | emitted)

    def prepare(*values, issue=None):
        leaves = [*consts, None, *values]

        def evaluate(role):
            def named(left: Term, right: Term) -> str:
                if role == EMIT_ROLES[1] and left.op == right.op == terms.ref(Term.leaf):
                    return "scores"
                return role
            return walks.evaluator(region, leaves, {}, product=issue, named=None if issue is None else named)

        # Products are named by side. Share results within a side, or across both with no custom issuer.
        carry = evaluate(CARRY_ROLES[1])
        emit = carry if issue is None else evaluate(EMIT_ROLES[1])
        return tuple((emit if term in emitted else carry)(term) for term in prepared)

    def reading_forms(chosen: list[Term], roles: tuple[str, str]) -> Callable:
        def named(left: Term, right: Term) -> str:
            return roles[0] if state in (left, right) else roles[1]

        def run(given: tuple, h, issue=None) -> tuple:
            known = {terms.key(term): value for term, value in zip(prepared, given, strict=True)}
            leaves = [*([None] * len(consts)), h]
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
