"""Error-aware extraction (docs/design/algebra.md §1.5), at dev time: a function's equal forms the e-graph
holds under every rule set, the stable ones among them (`rules.admitted(dev=True)`), proposed as candidates
(the form as written, the cheapest by time, the one the stable proposal prices cheapest), and each one's sums
compensated (the error-free derivation, §6.9: `printed.source`'s), each admitted by the accuracy gate its
caller holds (`admits`, check 1 over its draws, the one owner of the policy), and the cheapest admitted
chosen. Error is a candidate's, never an e-class fact: the forms of one class are equal in the reals and
differ in error, which depends on every operand form a candidate reads."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Hashable, Sequence

import jax

from dew._rime import cost, pricing, terms
from dew._rime.algebra import TypedJobBuilder, decode_checked_dag
from dew.algebra import engine, extract, factored, rules, walks
from dew.nn import programs
from dew.nn.kernels import setting
from tools.algebra import printed

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A form of the function: how it was proposed, its price in seconds (`cost.model`), and its function
    over the operands, returning the function's outputs in their structure."""

    name: str
    seconds: float
    function: Callable
    compensated: bool = False
    """Whether its sums are compensated (`printed.source`'s error-free derivation): proposed after every
    uncompensated form, each at its own form's price, its compensation in spans protected from the algebra's
    rewrites that no price reads (`compensated`)."""
    form: Callable | None = None
    """The uncompensated form it compensates; None for an uncompensated candidate, its own `function`."""
    program: str | None = None
    """The printed text `function` runs (`printed.reprinted`, a compensated one's `printed.source`), which
    tells one proposed program from another; None where no plain call writes it."""


class OutOfRange(ValueError):
    """No candidate `choose` proposed is in range (its `in_range`)."""


@dataclasses.dataclass(frozen=True)
class Choice:
    """The candidate chosen and every candidate proposed."""

    chosen: Candidate
    candidates: tuple[Candidate, ...]


VARIANTS = 4
"""The forms of each root the enumeration proposes (`EGraph.extract_multiple`), each beside the other roots'
cheapest, with the cheapest and the most stable extractions."""


def choose(function: Callable, operands: Sequence[jax.ShapeDtypeStruct], *, accurate: bool,
           saturation: engine.Saturation, admits: Callable[[Callable, Callable], bool],
           in_range: Callable[[Callable], bool] | None = None, baseline: Callable | None = None,
           equal: Sequence[tuple[int, int]] = (), linear: Sequence[int] = (),
           laws: Sequence[tuple[str, Callable]] = (), variants: int = VARIANTS) -> Choice:
    """`function`'s form chosen for operands of `operands`' shapes and dtypes: its candidates proposed in
    order of price (the form as written, the cheapest and the most stable extractions, and each root's
    forms beside the others' cheapest, `VARIANTS`, each distinct one priced as a whole, `_priced`), then each
    one's sums compensated (`compensated`), each program proposed once (`_distinct`), and the first the gate
    admits chosen (`admits(candidate, reference)`, whether `candidate` is as exact as `reference` from the
    float64 truth; docs/design/algebra.md §1.5, §6.5): under default numerics against
    the form as written, so one is always admitted; under the accurate numerics (`precision="accurate"`)
    against the form as written and every other candidate as exact as it, so a choice is never less
    accurate than any admissible form proposed, and a form that is not (one past the float's range) blocks
    none. With `in_range` (whether a candidate is finite wherever its float64 truth is), a candidate out of
    range is never eligible, the form as written with it: the first in range in price order is then the
    reference every other is admitted against; none in range is refused, as a rule the engine lacks. With
    `baseline` (a site's former arithmetic, `generate.TangentForm.baseline`), it is the reference in place of
    the form as written, never chosen itself: every candidate admitted against it, none standing admitted.
    `equal` holds pairs `(output, operand)`, each output equal to that operand in the reals (a derived
    tangent's recomputed meaning and the forward's value, `dew.nn.derived.tangents.derivative`), so a form may
    read the operand wherever it read the output's computation. `linear` names the operands the function is
    linear in (a derived tangent's directions), each of which a normalized quotient divides down before its
    coefficient multiplies it (`factored.normalized`). `laws` are forms of the function a law of its
    meaning states, each `(name, form)` over the same operands, exact over the reals (a unit norm's tangent
    through its outputs, `unit_norm.laws`): proposed beside the extractions, each at its own price. `variants`
    is each root's count of forms proposed (`VARIANTS`; a range filter's choice reads more, among forms one
    price apart, one ordering of a product in range where another is not)."""
    written, candidates = proposed(function, operands, saturation=saturation, equal=equal, linear=linear,
                                   laws=laws, variants=variants)
    return _chosen(written, candidates, admits=admits, accurate=accurate, in_range=in_range,
                   baseline=baseline)


def proposed(function: Callable, operands: Sequence[jax.ShapeDtypeStruct], *, saturation: engine.Saturation,
             equal: Sequence[tuple[int, int]] = (), linear: Sequence[int] = (),
             laws: Sequence[tuple[str, Callable]] = (),
             variants: int = VARIANTS) -> tuple[Candidate, list[Candidate]]:
    """`choose`'s proposal: the form as written and every candidate (`choose`), in order of price."""
    closed, shaped = jax.make_jaxpr(function, return_shape=True)(*operands)
    region = terms.region(closed)
    facts = setting.target()
    admitted = rules.admitted(accurate=False, dev=True)
    tree = jax.tree.structure(shaped)
    builder = TypedJobBuilder()
    _, roots = pricing.emit_bundle(builder, region, root_name="main", include_summed=True)
    for output, operand in equal:
        if (made := region.outputs[output]) is not None:
            builder.emit_union(made, terms.Term.leaf(len(closed.consts) + operand))
    nodes, seeds, root_bindings = builder.build()
    leaves_payload, params_payload = cost.region_payload(region, facts)
    literals_contract, expected_roots = cost.region_contract(region, roots=roots)
    outcome = engine.saturate_and_extract_native(
        nodes,
        seeds,
        root_bindings,
        region,
        admitted,
        facts,
        "fused",
        leaves_payload,
        params_payload,
        saturation=saturation,
        root_name="main",
        compute_before=True,
        also_extract_stable=True,
        per_root_variants=variants,
        literals=literals_contract,
        expected_roots=expected_roots,
    )
    before_cost = outcome["before_cost"]
    if before_cost is None:
        raise RuntimeError("compute_before=True returned no before_cost")
    written_seconds = float(before_cost[0]["valued"])
    cheapest_bundle, _, _, _, _ = extract.resolve_native_outcome(outcome)
    cheapest = engine.extract_bundle_forms(cheapest_bundle)
    proposed_forms: dict[str, list[terms.Term]] = {"cheapest": cheapest}
    if (stable_pair := outcome["stable"]) is not None:
        proposed_forms["stable"] = engine.extract_bundle_forms(decode_checked_dag(stable_pair[0]))
    for index, root_forms in enumerate(outcome["per_root_variants"]):
        for number, (form_dag, _form_cost) in enumerate(root_forms):
            form = decode_checked_dag(form_dag)
            if isinstance(form, terms.Term):
                proposed_forms[f"root {index}'s form {number}"] = [
                    *cheapest[:index], form, *cheapest[index + 1:]
                ]
    # Each root's quotient with its numerator cancelled over the reals (`factored.normalized`): a quotient
    # rule's `N' D - N D'` exactly, which no rounded rewrite reaches; an operand equal to an output read as
    # that output's computation (a derived tangent's saved forward value, `equal`), each linear operand
    # divided down before its coefficient multiplies it (a tangent's directions, `linear`).
    leaves = len(closed.consts)
    aliases = {terms.key(terms.Term.leaf(leaves + operand)): made for output, operand in equal
               if (made := region.outputs[output]) is not None}
    moving = [terms.Term.leaf(leaves + operand) for operand in linear]
    if (normal := factored.normalized(region, roots, aliases=aliases, linear=moving)) is not None:
        proposed_forms["normalized"] = normal
    written = _reprinted("as written", written_seconds, function, operands, tree)
    candidates, seen = [written], set()
    for name, chosen in proposed_forms.items():
        if (key := tuple(map(terms.key, chosen))) in seen:
            continue
        seen.add(key)
        valued = _valued(region, closed.consts, dict(zip(map(terms.key, roots), chosen, strict=True)), tree)
        price = _priced(region, chosen, facts, expected_roots=expected_roots)
        candidates.append(_reprinted(name, price, valued, operands, tree))
    for name, law in laws:
        # A law's form priced as its own program, each of its values once.
        stated = terms.region(jax.make_jaxpr(law)(*operands))
        price = _priced(stated, [term for term in stated.outputs if term is not None], facts)
        candidates.append(_reprinted(name, price, law, operands, tree))
    candidates = _distinct(candidates)
    candidates = _distinct([*candidates, *(found for candidate in candidates
                                           if (found := compensated(candidate, operands, tree)) is not None)])
    candidates.sort(key=lambda candidate: (candidate.compensated, candidate.seconds))
    return written, candidates


def _chosen(written: Candidate, candidates: list[Candidate], *, admits: Callable[[Callable, Callable], bool],
            accurate: bool, in_range: Callable[[Callable], bool] | None,
            baseline: Callable | None = None) -> Choice:
    """`choose`'s choice among `candidates`, `written` the form as written (`choose`'s `baseline` the
    reference in its place where given). Each candidate's range and admission are judged once, as the choice
    first needs them: under the default numerics none after the one chosen."""
    proposed_all = tuple(candidates)
    ranges: dict[int, bool] = {}

    def ranged(candidate: Candidate) -> bool:
        if in_range is None:
            return True
        if (found := ranges.get(id(candidate))) is None:
            found = ranges[id(candidate)] = in_range(candidate.function)
        return found

    # The form as written is judged first, as the anchor; where it is out of range, the first in range in
    # price order is.
    if not ranged(written):
        if (kept := next((candidate for candidate in proposed_all if ranged(candidate)), None)) is None:
            names = [found.name for found in proposed_all]
            raise OutOfRange("no candidate is finite wherever its truth is: the engine holds no rule "
                             f"reaching a form in range (proposed {names})")
        written = kept
    # The anchor every candidate is admitted against: the form as written, which stands admitted itself, or
    # the baseline, a reference alone.
    anchor, standing = (written.function, written) if baseline is None else (baseline, None)
    admissions: dict[int, bool] = {}

    def admitted(candidate: Candidate) -> bool:
        if (found := admissions.get(id(candidate))) is None:
            found = admissions[id(candidate)] = ranged(candidate) and (
                candidate is standing or admits(candidate.function, anchor))
        return found

    if not accurate:
        # The first in price order admitted: no later candidate judged.
        first = next((candidate for candidate in proposed_all if admitted(candidate)), None)
        if first is not None:
            return Choice(first, proposed_all)
        raise ValueError("no candidate is as exact as its baseline: the gate admits none")

    # Under the accurate numerics, every admitted candidate but the standing one (the anchor itself) is a
    # reference too: the first admitted in price order as exact as every other reference is chosen. One not
    # admitted (a regrouping past the float's range where the form as written is finite) raises no bar and is
    # never chosen; so a reference a candidate is as exact as bars none whatever its admission, which is then
    # never judged (every proposal's range, judged before any choice, took most of a generation's time).
    def bars(candidate: Candidate, reference: Candidate) -> bool:
        return not admits(candidate.function, reference.function) and admitted(reference)

    for candidate in proposed_all:
        if admitted(candidate) and not any(
                bars(candidate, reference) for reference in proposed_all
                if reference is not standing and reference.function is not candidate.function):
            return Choice(candidate, proposed_all)
    raise ValueError("no candidate is as exact as every other: the gate admits none")


def compensated(candidate: Candidate, operands: Sequence[jax.ShapeDtypeStruct], tree) -> Candidate | None:
    """The dev-time error-free derivation (`printed.source`, §6.9): keep additions, subtractions and the
    products summed by them or by a reduction as pairs. The residuals go into protected operations,
    not equalities over the reals, in which they would be extracted as zero. As with any
    stable candidate, the caller's gate checks the actual requested range, including overflow and
    underflow. Proposed after uncompensated forms at its written form's price (`Candidate.compensated`).
    Return None when there is no transform to apply, or the candidate cannot be printed."""
    closed = jax.make_jaxpr(candidate.function)(*operands)
    try:
        text, used = printed.source(closed, "compensated", compensated=True)
    except printed.Unprintable as unprintable:
        _log.debug("candidate %s has no compensated form: %s", candidate.name, str(unprintable))
        return None
    if not used:
        return None
    flat = printed.loaded(text, "compensated")
    return Candidate(f"{candidate.name}, compensated", candidate.seconds,
                     lambda *values: jax.tree.unflatten(tree, list(flat(*values))), compensated=True,
                     form=candidate.function, program=text)


def _reprinted(name: str, seconds: float, function: Callable, operands: Sequence[jax.ShapeDtypeStruct],
               tree) -> Candidate:
    """A candidate measured as its printed text computes it (`printed.reprinted`), what a generated module
    of it computes, that text its program; one no plain call writes (`printed.Unprintable`) as it is."""
    found = printed.reprinted(function, operands, tree)
    if found is None:
        return Candidate(name, seconds, function)
    measured, text = found
    return Candidate(name, seconds, measured, program=text)


def _distinct(candidates: Sequence[Candidate]) -> list[Candidate]:
    """`candidates` in their order, each program once: a later one whose printed program an earlier one's
    is (another extraction printing as the form as written does) is the same measurement, and the gate,
    pairwise, would compare a program with itself (§1.5). One no plain call writes is kept; its extraction
    is told apart by its terms alone."""
    kept, programs = [], set()
    for candidate in candidates:
        if candidate.program is not None:
            if candidate.program in programs:
                continue
            programs.add(candidate.program)
        kept.append(candidate)
    return kept


def _priced(
    region: terms.Region,
    chosen: list[terms.Term],
    target,
    *,
    expected_roots: Sequence[tuple[Sequence[int] | None, str | None]] | None = None,
) -> float:
    """The price of `chosen` together on `target`, each shared value once: extracted from an unsaturated
    graph of `region`'s facts holding them, where no rule has made another form of theirs."""
    return pricing.price_fused_unsaturated(
        region, target, roots=chosen, expected_roots=expected_roots
    ).value


def _valued(region: terms.Region, consts, chosen: dict[Hashable, terms.Term], tree) -> Callable:
    """The function `region`'s program computes with each root in its chosen form (`chosen`, by the root's
    key, `terms.key`), over its operands: each output its root's form, a literal output its literal, in the
    program's output structure `tree`, an equation outside the language evaluated where a form reads its
    leaf, over its own inputs' chosen forms (the roots too), so the candidate computes the forms it was
    priced as."""
    def valued(*operands):
        value = walks.evaluator(region, [*consts, *operands], {}, chosen=chosen)
        outputs = [literal if term is None else value(chosen.get(terms.key(term), term))
                   for term, literal in zip(region.outputs, region.literal_outputs, strict=True)]
        return jax.tree.unflatten(tree, outputs)
    return valued
