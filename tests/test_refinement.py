"""A residual-read loop's refinement term (`dew.objectives.refinement`): one trainable query of the loop's
field at a drawn point of the walk the objective's own forward ran, each document's time drawn once by its id,
its term joined to the task's prediction by the mass the task scores it with."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import TINY_DECODER
from reference_error import assert_computes_the_oracle, assert_fp32_reduction_bound, widened
from sharded import between_devices
from test_residual_reads import VOCAB, _unet, decoder, ids, moved_reads

from dew.batch import DOCUMENTS_FIELD, FROZEN, LOOP_PASSES, TEXT_KEY, VALID_ROWS, freeze, unboxed
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import Checkpointable, DataPartition
from dew.data.pipeline import mix
from dew.data.text import ByteTokenizer
from dew.decision import Choice, DecisionObjective, Specials
from dew.decision.data import ParseExample
from dew.decision.head import LabelReadout
from dew.decision.layout import Labels, SegmentLayout
from dew.diffusion.discrete import MDLM
from dew.diffusion.presets import Flow
from dew.distributed.placement import Layout
from dew.inputs import Field, InputSpec
from dew.layout import coordinates
from dew.mesh import DEFAULT_RULES
from dew.nn.backbones import SimpleDiT
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.loop_gathering import handed_copies
from dew.nn.backbones.looping import refined_point as point
from dew.nn.hyper_connections import HyperConnections
from dew.nn.inputs import DenoisingCondition
from dew.nn.pass_rules import MemoryBank, ResidualReads, TimeReads, bank_point, read_scope
from dew.nn.protocols import GATHERED_COPY, REFINEMENT
from dew.nn.sharding import placing
from dew.objectives.base import TEACHER, Aux, Ratio, Step, Weighted
from dew.objectives.diffusion import DiffusionObjective, MaskedDiffusionObjective
from dew.objectives.distillation import DistillationObjective, prediction_of
from dew.objectives.lm import ProbabilityWeights
from dew.objectives.lm.objective import LMObjective
from dew.objectives.refinement import (
    Ends,
    RefinementLoss,
    Sums,
    document_sums,
    query_rngs,
    refinement_sums,
    refinement_terms,
    terms_of,
    times,
    walks,
)
from dew.sampling import Euler
from dew.training import MeshSpec

LOOP = Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3)))
"""A walk by time of two passes: its first pass's offsets X and its last estimate's Y."""

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def step(rows: int, seed: int = 0, *, places=None, count=None) -> Step:
    """A training step over `rows` rows, the update's examples `places` of `count` (every one by default)."""
    places = jnp.arange(rows, dtype=jnp.int32) if places is None else jnp.asarray(places, jnp.int32)
    return Step(jnp.asarray(0), jax.random.key(seed), None, example_key=jax.random.key(seed + 1),
                example_index=places, example_count=rows if count is None else count)


def ratio(statistics) -> Ratio:
    """A loss's statistics, a numerator over its mass (`Ratio`), as each objective here states them."""
    assert isinstance(statistics, Ratio), type(statistics).__name__
    return statistics


def reported(aux: Aux) -> Ratio:
    """The refinement term a loss reported beside it (`Aux.pooled`), its numerator and its mass."""
    return ratio(aux.pooled["refinement"])


def halves(*document_ids: int) -> np.ndarray:
    """Documents' ids as `DOCUMENTS_FIELD` holds them, a slot each: their high and low 32-bit halves."""
    held = np.asarray(document_ids, np.int64)
    return np.stack([(held >> 32).astype(np.int32), (held & 0xFFFFFFFF).astype(np.uint32).view(np.int32)], -1)


def test_a_documents_term_is_its_blocks_errors_over_their_travel_its_own_tokens_alone():
    """Each document's term is ‖G - Y‖² over ‖Y - X‖², each summed over its blocks, its own tokens and
    features (a window's filler, -1, in none): one ratio of sums, a block it did not travel erring all the
    same, two blocks' opposite errors each counting, as no sum of errors before their squares would. Only G
    trains: X and Y, the walk's ends, take no gradient, and neither does the point between them, which is X
    at τ = 0 and Y at 1. Every value a small integer, each ratio float32's own rounding of it."""
    first = np.arange(2 * 2 * 5 * 2, dtype=np.float32).reshape(2, 2, 5, 2) % 7
    owned = np.array([[0, 0, 1, 1, -1], [2, 2, 2, -1, -1]], np.int32)
    moved = np.zeros_like(first)
    moved[0, 0, 0] = (2, 0)  # document 0's first block travels 4
    moved[1, 0, 1] = (0, 4)  # its second 16
    moved[0, 0, 2] = (2, 2)  # document 1's first block travels 8; its second none
    moved[:, 1, 0] = (4, 0)  # document 2's blocks each travel 16
    moved[:, 0, 4] = (9, 9)  # filler, which no document reads
    last = first + moved
    error = np.zeros_like(first)
    error[0, 0, 1] = (1, 1)  # document 0: 2 over 4 + 16
    error[1, 0, 3] = (3, 0)  # document 1's untraveled block errs: 9 over 8
    error[0, 1, 1] = (1, 0)  # document 2's blocks err one way, then the other: 2 over 32
    error[1, 1, 2] = (-1, 0)
    error[:, 0, 4] = (5, 5)
    estimate = last + error
    x, y, g = jnp.asarray(first), jnp.asarray(last), jnp.asarray(estimate)
    def ratios(g, x, y):
        # Each document's term as the loss takes it (`terms_of`): its errors over its travel.
        errors, travels = document_sums(g, x, y, jnp.asarray(owned), 3)
        return terms_of(Sums(errors, travels, jnp.zeros((), jnp.float32)))

    np.testing.assert_array_equal(ratios(g, x, y), np.array([2 / 20, 9 / 8, 2 / 32], np.float32))

    def summed(x, y, g):
        return jnp.sum(ratios(g, x, y))

    dx, dy, dg = jax.grad(summed, argnums=(0, 1, 2))(x, y, g)
    assert not np.any(np.asarray(dx)) and not np.any(np.asarray(dy)) and np.any(np.asarray(dg))
    tau = jnp.full((2, 5), 0.25, jnp.float32)
    dx, dy = jax.grad(lambda a, b: jnp.sum(point(a, b, tau)), argnums=(0, 1))(x, y)
    assert not np.any(np.asarray(dx)) and not np.any(np.asarray(dy))
    np.testing.assert_array_equal(point(x, y, jnp.zeros((2, 5))), first)
    np.testing.assert_array_equal(point(x, y, jnp.ones((2, 5))), last)

    # A tie goes to the first pass, the second document prefers the middle one and the third the
    # last. Only the last uses the continued teacher, as does the unscored slot.
    policy = RefinementLoss(1, target="best", target_passes=6)
    unit = jnp.ones(4)
    scores = [jnp.array(row) for row in ((0, 1, 2, 0), (0, 0, 1, 0), (1, 1, 0, 0))]
    best = policy.best(scores, unit, jnp.arange(4), jnp.array([1., 1., 1., 0.]))
    np.testing.assert_array_equal(best, [0, 1, 2, 2])
    start = jnp.zeros((1, 2, 2, 1))
    walk = Ends(start[0], start, start + 2, estimates=jnp.stack([start + 1, start + 2]),
                total_passes=jnp.int32(3))
    packed = {"documents": jnp.zeros((2, 2, 2)), "segments": jnp.array([[1, 2], [1, 2]]),
              "model": decoder(Loop(3, step_norm=False, rule=LOOP.rule))}
    # Three time-one steps add three. A query at time zero returns zero, travel to the endpoint is 25.
    found = refinement_terms(lambda site, anchor, at, tau, store: at + jnp.max(tau), {"": walk}, step(2),
                             rows=2, query_times=jnp.zeros((2, 3)), term=policy, best=best, **packed)
    np.testing.assert_array_equal(found, np.array([0, 1 / 25, 1, 1], np.float32))
    # A walk that drew one pass, whose first is its last, halts at neither however its scores tie: two passes
    # past it read the times the walk's second and third would, 0 then 1, adding one and two, so each
    # document's query at a quarter of the way to 3 (2) errs by one over its travel of nine. Read at time
    # one twice and halted, its term was none.
    drawn = Ends(start[0], start, start, total_passes=jnp.int32(1))
    found = refinement_terms(lambda site, anchor, at, tau, store: at + jnp.max(tau) + 1, {"": drawn}, step(2),
                             rows=2, query_times=jnp.full((2, 3), 0.25), best=jnp.zeros(4, jnp.int32),
                             term=RefinementLoss(1, target="endpoints", extra_target_passes=2), **packed)
    np.testing.assert_array_equal(found, np.full(4, 1 / 9, np.float32))


def walked_terms(first: np.ndarray, last: np.ndarray, segments: np.ndarray,
                 documents: np.ndarray) -> np.ndarray:
    """`refinement_terms` of one site's walk (`first`, `last`, `[1, rows, S, D]`) laid out by `segments`
    (`[rows, S]`, from 1, 0 at filler) naming `documents` (`DOCUMENTS_FIELD`), its field a fixed elementwise
    function of the point and the time, as one forward's query is of each place's."""
    ends = {"": Ends(jnp.zeros(first.shape[1:]), jnp.asarray(first), jnp.asarray(last))}

    def query(_site, anchor, at, tau, _store):
        return at * 1.5 + 0.25

    return np.asarray(refinement_terms(query, ends, step(first.shape[1]), rows=first.shape[1],
                                       documents=jnp.asarray(documents), segments=jnp.asarray(segments)))


def test_documents_packed_together_take_the_terms_they_take_apart():
    """Two documents packed into one row beside a window's filler draw the times they draw in rows of their
    own (a time a document, by its id) and take, bit for bit, the terms they take apart, their own places'
    alone: a term is its document's, wherever a run packs it, and filler, which every row's tail holds,
    adds to none."""
    rng = np.random.default_rng(4)
    first = rng.standard_normal((1, 1, 10, 3)).astype(np.float32)
    last = first + rng.standard_normal(first.shape).astype(np.float32)
    together = walked_terms(first, last, np.array([[1, 1, 1, 1, 2, 2, 2, 0, 0, 0]]),
                            halves(11, 2**33 + 5)[None])
    # Each alone at the head of its own row, the rest of the row filler of other values.
    moved = [np.roll(first, -4, axis=2), np.roll(last, -4, axis=2)]
    apart_first = np.concatenate([first, moved[0] + 1], axis=1)
    apart_last = np.concatenate([last, moved[1] - 1], axis=1)
    apart_first[0, 1, :3], apart_last[0, 1, :3] = first[0, 0, 4:7], last[0, 0, 4:7]
    apart = walked_terms(apart_first, apart_last, np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                                                            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]]),
                         np.stack([halves(11, -1), halves(2**33 + 5, -1)]))
    # The packed row's slots 0 and 1 are its documents; each lone row's slot 0 its own.
    np.testing.assert_array_equal(together[:2], apart[[0, 2]])


def lm(refinement: RefinementLoss | None = None, *, scored=False) -> LMObjective:
    return LMObjective(decoder(LOOP), 12, pad_id=0, refinement=refinement, token_accuracy=False,
                       pass_weights="mean" if scored else None)


def test_a_walk_of_several_streams_a_token_takes_the_terms_of_its_streams_folded_into_one_width():
    """A hyper-connected decoder's walk carries several streams a token (`[blocks, rows, S, M, D]`, its
    anchor `[rows, S, M, D]`): each document's term sums every stream of its own tokens, bit for bit the
    terms of the same walk with each token's streams folded into one width (`[blocks, rows, S, M * D]`),
    packed documents and filler alike, and a row a document beside places the forward read as padding
    (row 16547: a token's streams were read as a second token axis, and refused). Every value a small
    integer, so each sum is exact whatever its order."""
    rng = np.random.default_rng(3)
    rows, length = 2, 5
    first, moved, error = (rng.integers(-3, 4, (2, rows, length, 3, 2)).astype(np.float32) for _ in range(3))
    last, estimate = first + moved, first + moved + error
    segments = np.array([[1, 1, 2, 2, 0], [1, 1, 1, 2, 0]], np.int32)
    real = jnp.asarray(segments > 0)
    numbered = {"documents": jnp.asarray(np.stack([halves(4, 7), halves(9, 12)])),
                "segments": jnp.asarray(segments), "query_times": jnp.zeros((rows, 3))}

    def terms(*, folded: bool, **laid) -> np.ndarray:
        def shaped(values: np.ndarray) -> jax.Array:
            return jnp.asarray(values.reshape(*values.shape[:-2], -1) if folded else values)

        walk = Ends(shaped(np.zeros_like(first[0])), shaped(first), shaped(last), estimate=shaped(estimate))
        return np.asarray(refinement_terms(None, {"": walk}, step(rows), rows=rows, **laid))

    for laid in (numbered, {"real": real, "query_times": jnp.zeros(rows)}):
        found = terms(folded=False, **laid)
        np.testing.assert_array_equal(found, terms(folded=True, **laid))
        assert np.all(np.isfinite(found)) and np.count_nonzero(found) == len(found)


def test_the_loss_takes_the_term_at_its_weight_and_the_walks_ends_train_nothing():
    """A refinement term joins the training loss at its weight: the cross entropy's numerator plus the weight
    times the documents' target-weighted term, over the cross entropy's mass, the term's own. It trains the
    loop's block alone, through its one query: the walk's ends are cut from the gradient, so the embedding
    takes none of it, bit for bit. A validation pass, which does not train, takes no term."""
    rows = ids(2, 13, seed=5)
    rows = rows.at[1, 9:].set(0)  # the second row's tail padding counts no target
    batch = {TEXT_KEY: rows}
    refined, plain = lm(RefinementLoss(0.5, target="best"), scored=True), lm(scored=True)
    variables = moved_reads(plain.init(jax.random.key(0)), 9)
    at = step(2)
    stats, aux = refined.loss(variables, batch, at)
    joined, task, term = ratio(stats), ratio(plain.loss(variables, batch, at)[0]), reported(aux)
    np.testing.assert_array_equal(joined.total, task.total + (0.5 * term.total).astype(task.total.dtype))
    np.testing.assert_array_equal(joined.mass, task.mass)
    np.testing.assert_array_equal(term.mass, task.mass)
    shown = {name: ratio(aux.pooled[f"refinement/{name}"]) for name in ("low", "mid", "high", "still")}
    assert sum(shown[name].mass for name in ("low", "mid", "high")) == term.mass and shown["still"].total == 0

    mixed = DistillationObjective(refined, plain, alpha=0, divergence="selected")
    distilled = ratio(mixed.loss({**variables, TEACHER: variables}, batch, at)[0])
    _, units = refined.scored_units(variables, batch, at)
    for actual in (distilled.total, units.sum()):
        assert_fp32_reduction_bound(float(actual), float(joined.total), float(joined.total), units.size)

    def term_total(params):
        return reported(refined.loss({**variables, "params": params}, batch, at)[1]).total

    trained = jax.grad(term_total)(variables["params"])
    block = {name for name in trained if name.startswith(("layers_", "loop_"))}
    outside = set(trained) - block
    assert "embed_tokens" in outside, sorted(trained)
    assert any(np.any(np.asarray(leaf)) for name in block for leaf in jax.tree.leaves(trained[name]))
    assert not [name for name in outside
                if any(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(trained[name]))]
    validated = [objective.reduce_loss(objective.validation_loss(variables, batch, at)[0])[0]
                 for objective in (refined, plain)]
    np.testing.assert_array_equal(*validated)


def test_a_rows_padding_takes_no_part_in_its_term_and_frozen_weights_are_read_as_the_forward_reads_them():
    """A row's term is its real tokens' alone: a row padded past its tokens takes, bit for bit, the term it
    takes padded with other tokens, as its padding is no real slot of the forward's. A decoder whose
    embedding is held frozen queries its field with the frozen weights the forward read, bit for bit."""
    objective = lm(RefinementLoss(1.0))
    variables = moved_reads(objective.init(jax.random.key(0)), 16)
    row = ids(1, 9, seed=17)
    laid = coordinates(valid=jnp.broadcast_to(jnp.arange(13) < 9, (2, 13)), right_padded=True)
    def reports(padding, filler):
        tokens = jnp.concatenate([jnp.concatenate([row, padding], axis=1), filler], axis=0)
        batch = {TEXT_KEY: tokens, "text_coordinates": laid, VALID_ROWS: np.array([True, False])}
        return objective.loss(variables, batch, step(2))[1].pooled

    same = reports(jnp.zeros((1, 4), row.dtype), jnp.zeros((1, 13), row.dtype))
    changed = reports(ids(1, 4, seed=23), ids(1, 13, seed=24))
    for metric in ("refinement", "refinement/travel"):
        a, b = ratio(same[metric]), ratio(changed[metric])
        np.testing.assert_array_equal((a.total, a.mass), (b.total, b.mass))
    alone = reported(objective.loss(variables, {TEXT_KEY: row}, step(1))[1])
    held = freeze(variables, lambda path: "embed" not in "/".join(map(str, path)))
    refined = reported(objective.loss(held, {TEXT_KEY: row}, step(1))[1])
    np.testing.assert_array_equal(refined.total, alone.total)


def test_two_microbatches_of_unequal_mass_pool_to_the_whole_update():
    """A step split into two microbatches of unequal target mass pools its parts' statistics to the whole
    batch's: each part's loss numerator is its cross entropy's plus the weight times its term's, over its own
    mass, which its term shares, so the parts' masses sum to the whole's and the update reads their numerators
    summed over it. Each document draws its time by its place in the update, not its row in the part: the part
    read with its rows, and their places, swapped takes its term bit for bit, which times drawn by row would
    swap."""
    rows = ids(4, 13, seed=6)
    rows = rows.at[1, 5:].set(0).at[3, 10:].set(0)
    refined, plain = lm(RefinementLoss(0.75)), lm()
    variables = moved_reads(plain.init(jax.random.key(0)), 10)

    def part(objective: LMObjective, places: list[int]) -> tuple[Ratio, Aux]:
        index = jnp.asarray(places)
        at = step(len(places), places=index, count=4)
        stats, aux = objective.loss(variables, {TEXT_KEY: rows[index]}, at)
        return ratio(stats), aux

    parts = []
    for places in ([0, 1], [2, 3]):
        (stats, aux), task = part(refined, places), part(plain, places)[0]
        term = reported(aux)
        np.testing.assert_array_equal(stats.total, task.total + (0.75 * term.total).astype(task.total.dtype))
        np.testing.assert_array_equal(stats.mass, task.mass)
        np.testing.assert_array_equal(term.mass, task.mass)
        parts.append(stats)
    assert parts[0].mass != parts[1].mass
    whole = ratio(refined.loss(variables, {TEXT_KEY: rows}, step(4))[0])
    np.testing.assert_array_equal(ratio(Ratio.pooled(parts)).mass, whole.mass)
    swapped = reported(part(refined, [3, 2])[1])
    np.testing.assert_array_equal(swapped.total, reported(part(refined, [2, 3])[1]).total)


exact = functools.partial(assert_computes_the_oracle, roundings=10_000)


@pytest.mark.parametrize("floor", [0.25, 0.05])
def test_a_term_joins_a_normalized_probability_weighted_loss_at_its_predictions_mass(floor):
    """Beside targets weighed by their normalized probability (`ProbabilityWeights`), alike at a floor above
    each or not, the documents' term takes the prediction's effective mass (row 17952): the loss and its
    gradient are the task's plus the weight times the term's mean, over a batch or two microbatches of
    unequal mass pooled; and in a distillation, its cross entropy gated by each target's probability or not,
    the student's share of it at the term's own mass (row 19305)."""
    rows = ids(4, 13, seed=11).at[1, 5:].set(0).at[3, 10:].set(0)
    batch, at = {TEXT_KEY: rows}, step(4)
    with jax.enable_x64(new_val=True):
        model = decoder(LOOP).clone(dtype=jnp.float64)
        plain, refined = (LMObjective(model, 12, pad_id=0, ema_decay=None, refinement=term,
                                      token_weights=ProbabilityWeights(floor=floor, normalized=True))
                          for term in (None, RefinementLoss(0.5)))
        variables = widened(moved_reads(plain.init(jax.random.key(0)), 10))

        def joined(variables):
            stats, aux = refined.loss(variables, batch, at)
            return refined.reduce_loss(stats)[0], (prediction_of(stats).mass, reported(aux).mass)

        def apart(variables):
            return (plain.reduce_loss(plain.loss(variables, batch, at)[0])[0]
                    + 0.5 * reported(refined.loss(variables, batch, at)[1]).mean()[0])

        (loss, (task_mass, mass)), gradient = jax.value_and_grad(joined, has_aux=True)(variables)
        exact(np.asarray(mass), np.asarray(task_mass), "a term's mass")
        jax.tree.map(lambda got, held: exact(np.asarray(got), np.asarray(held), "a term's loss and gradient"),
                     (loss, gradient), jax.value_and_grad(apart)(variables))
        parts = [prediction_of(refined.loss(variables, {TEXT_KEY: rows[jnp.asarray(places)]},
                                            step(2, places=places, count=4))[0])
                 for places in ([0, 1], [2, 3])]
        assert float(parts[0].mass) != float(parts[1].mass)
        exact(np.asarray(Ratio.pooled(parts).mean()[0]), np.asarray(loss), "microbatches' pooled loss")

        teacher = LMObjective(model.clone(), 12, pad_id=0, ema_decay=None)
        both = {**widened(DistillationObjective(refined, teacher).init(jax.random.key(2))),
                "params": variables["params"]}
        for gate in ("none", "probability"):
            task, whole = (DistillationObjective(student, teacher, alpha=0.4, ce_gate=gate)
                           for student in (plain, refined))
            stats, aux = whole.loss(both, batch, at)
            exact(np.asarray(whole.reduce_loss(stats)[0] - task.scalar_loss(both, batch, at)[0]),
                  np.asarray(0.6 * 0.5 * reported(aux).mean()[0]), f"a distilled term, gate {gate}")


def test_the_best_pass_is_ranked_by_its_own_normalized_weights():
    """`RefinementLoss(target="best")` beside normalized probability weights ranks each pass by its own
    targets' weights over their sum, not by the mixture's (rows 18769, 18848): of two targets, a first pass
    at cross entropies 0.1 and 4 (0.30 by its own weights, 0.90 by the mixture's) is a document's best over
    a last at 1 and 1 (1.00 and 0.85), so its term is the one whose end is the first pass."""
    with jax.enable_x64(new_val=True):
        model, batch, at = decoder(LOOP).clone(dtype=jnp.float64), {TEXT_KEY: jnp.asarray([[1, 2, 3]],
                                                                                          jnp.int32)}, step(1,
                                                                                                            seed=18848)
        objective = LMObjective(model, 2, pad_id=0, pass_weights=(0.5, 0.5),
                                token_weights=ProbabilityWeights(0.05, normalized=True),
                                refinement=RefinementLoss(0.5, target="best"))
        variables = widened(moved_reads(objective.init(jax.random.key(18848)), 15))
        trunk, inputs = objective._scored_trunk(model), batch[TEXT_KEY][:, :-1]
        last, sown = trunk.apply(variables, inputs, train=False, mutable=["exits"], method="hidden_states")
        states = np.concatenate([np.asarray(pass_states[0], np.float64) for pass_states in (
            *objective._looped().exit_passes(sown).states, last)])
        # The head that reads those cross entropies off the two passes' states: one logit a row above zeros.
        logits = np.zeros((4, VOCAB))
        logits[range(4), [2, 3, 2, 3]] = np.log((VOCAB - 1) / np.expm1([0.1, 4.0, 1.0, 1.0]))
        head = variables["params"]["lm_head"]
        variables["params"]["lm_head"] = {**head, "kernel": jax.tree.map(
            lambda leaf: jnp.asarray(np.linalg.lstsq(states, logits, rcond=None)[0], leaf.dtype),
            head["kernel"])}
        scores = objective.token_scores(variables, batch[TEXT_KEY], train=True, exits=True, refinement=True)
        exact(np.stack([np.ravel(scores.exits[0][0]), np.ravel(scores.losses)]),
              np.asarray([[0.1, 4.0], [1.0, 1.0]]),
              "the passes' losses")
        _, (drawn, documents, segments), _ = objective._query(variables, objective._text(batch), batch, at)

        def query(_site, anchor, point, tau, _store):
            return trunk.apply(variables, anchor, point, tau, inputs, train=True, method="refined")

        first, final = (refinement_terms(query, walks(scores.refinement), at, rows=1, documents=documents,
                                         segments=segments, real=jnp.ones((1, 2), bool), query_times=drawn,
                                         term=objective.refinement, model=model, best=jnp.asarray([best]))[0]
                        for best in (0, 1))
        term = np.asarray(reported(objective.loss(variables, batch, at)[1]).mean()[0])
        exact(term, np.asarray(first), "the best pass's term")
        with pytest.raises(AssertionError):
            exact(term, np.asarray(final), "the last pass's term")


def test_a_refined_query_reads_the_publications_its_block_imports_from_its_walks_store_alone():
    """A refined query from the point between a walk's ends is the forward's own estimate there, bit for bit,
    reading what its block's later passes read from outside it as the walk sowed it: a whole two-layer stack
    whose second layer reads the first's keys (`kv_shared_layers`) imports nothing, so its query enters an
    empty store, as each of its passes does, and a term continuing its teacher two passes past the walk
    trains on it (its query was refused, asking for the store no layer outside the block leaves); a block
    whose later passes read their first pass's keys (`Loop.pass_kv_window`) imports them, its query
    refused without the walk's store, or with one missing them or holding no layer's row of them, where it
    read its layers as a first pass."""
    tokens = ids(length=6)

    def estimated(model):
        variables = moved_reads(jax.jit(model.init)(jax.random.key(0), tokens), 5)
        forward = model.apply(variables, tokens, loop_refining=0.25, mutable=[REFINEMENT])[1][REFINEMENT]
        walk = model.apply(variables, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
        at = point(walk["first"][0], walk["last"][0], jnp.full(tokens.shape, 0.25))

        def query(store):
            return model.apply(variables, walk["anchor"][0], at, 0.25, tokens, method="refined", store=store)

        sown = walk["store"][0] if "store" in walk else None
        np.testing.assert_array_equal(query(sown), forward["estimate"][0])
        return query, sown

    shared = decoder(LOOP).clone(kv_shared_layers=(1,))
    estimated(shared)
    windowed, sown = estimated(decoder(dataclasses.replace(LOOP, pass_kv_window=2)))
    for store in (None, {}, dict.fromkeys(sown)):
        with pytest.raises(ValueError):
            windowed(store)

    objective = LMObjective(shared, 12, pad_id=0, refinement=RefinementLoss(1.0, target_passes=4),
                            token_accuracy=False)
    held = moved_reads(objective.init(jax.random.key(0)), 5)
    batch = {TEXT_KEY: np.asarray(ids(2, 13, seed=7))}

    def loss(params):
        return objective.reduce_loss(objective.loss({**held, "params": params}, batch, step(2))[0])[0]

    value, gradients = jax.value_and_grad(loss)(held["params"])
    assert np.isfinite(float(value))
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(gradients))


@pytest.mark.mesh(devices=2)
def test_the_term_costs_one_query_of_the_field():
    """Teacher continuations reuse block matrices. Frozen whole matrices never move. The reads' own tables
    (`pass_rules.read_scope`) sum their gradients once a program that reads them, the walk's passes and the
    field's query each (`sharding.Replicas`, row 19614), never once a layer a pass."""
    batch = {TEXT_KEY: np.asarray(ids(2, 13, seed=7))}
    refined, plain = lm(RefinementLoss(1.0)), lm()
    query = 3 * plain.model.refined_flops(plain.real_lengths(batch))
    assert refined.training_flops(None, batch) == plain.training_flops(None, batch) + query

    mesh, layout = MeshSpec(fsdp=2).build(jax.devices()[:2]), Layout(min_shard=1, frozen_whole=True)

    def moved(refinement, frozen=False, handed=False, reads=False):
        objective = LMObjective(decoder(Loop(2, step_norm=False, rule=LOOP.rule, gathered=True)), 12,
                                refinement=refinement, pad_id=0, token_accuracy=False)
        variables = unboxed(objective.init(jax.random.key(0)))
        if frozen:
            variables = freeze(variables, lambda path: "mlp" not in path)
        held = variables[FROZEN if frozen else "params"]
        matrices = {x.shape for path, x in jax.tree_util.tree_leaves_with_path(held) if x.ndim >= 2
                    and reads == any(read_scope(str(getattr(key, "key", ""))) for key in path)}
        def loss(params, other):
            if handed:
                other[GATHERED_COPY] = handed_copies(params, ("fsdp",), mesh, objective.model.summed_reads)
            return objective.reduce_loss(objective.loss({**other, "params": params}, batch, step(2))[0])[0]
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            tree = jax.device_put(variables, layout.shardings(mesh, variables))
            compiled = jax.jit(jax.grad(loss)).lower(tree.pop("params"), tree).compile()
        moves = {"all-gather"} if frozen else {"all-gather", "reduce-scatter", "all-reduce"}
        return sum(shape in matrices for op in between_devices(compiled)
                   if moves & {op.op, *op.fused} for shape in op.shapes)

    baseline = moved(None)
    assert moved(RefinementLoss(0.5)) == baseline
    teacher = RefinementLoss(0.5, target_passes=4)
    assert moved(teacher) <= baseline
    assert moved(teacher, reads=True) <= 2 * moved(None, reads=True)
    assert not any(moved(teacher, frozen=True, handed=window) for window in (False, True))


def masked_diffusion(refinement: RefinementLoss | None):
    model = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                 "causal": False, "loop": LOOP})
    return MaskedDiffusionObjective(model, MDLM(mask_id=VOCAB - 1)(), 12, ema_decay=None,
                                    refinement=refinement)


def dit_diffusion(refinement: RefinementLoss | None):
    model = SimpleDiT(patch_size=4, emb_features=32, num_layers=2, num_heads=2, mlp_ratio=1, loop=LOOP)
    return DiffusionObjective(model, Flow(), InputSpec(Field("image", (8, 8, 3))), solver=Euler(), steps=2,
                              ema_decay=None, refinement=refinement)


FAMILIES = {
    "masked diffusion": (masked_diffusion, lambda: {TEXT_KEY: ids(2, 12, seed=12)}),
    "transformer diffusion": (dit_diffusion,
                              lambda: {"image": jax.random.uniform(jax.random.key(13), (2, 8, 8, 3))}),
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_diffusion_objectives_term_joins_its_loss_at_its_tasks_mass_for_one_query(family):
    """A masked diffusion's term, each document's weighed by its real tokens, and a transformer denoiser's,
    each example's by its row, joins the training loss at the task's own mass: the loss's numerator is the
    task's plus the weight times the documents' mass-weighted term, over the task's mass; and its work is
    one trained query and one detached evaluation to extend the teacher."""
    build, batch_of = FAMILIES[family]
    refined, plain = build(RefinementLoss(0.25, target_passes=3)), build(None)
    variables = moved_reads(plain.init(jax.random.key(0)), 14)
    batch, at = batch_of(), step(2)
    stats, aux = refined.loss(variables, batch, at)
    task = plain.loss(variables, batch, at)[0]
    joined, task, term = ratio(stats), ratio(task), reported(aux)
    assert float(term.total) > 0 and float(term.mass) > 0
    np.testing.assert_array_equal(joined.total, task.total + (0.25 * term.total).astype(task.total.dtype))
    np.testing.assert_array_equal(joined.mass, task.mass)
    if family == "transformer diffusion":
        host = jax.tree.map(np.asarray, batch)
        query = 4 * plain.model.refined_flops(plain.model.image_lengths(plain.latent_shape, 2))
        assert refined.training_flops(None, host) == plain.training_flops(None, host) + query


def decision_objective(refinement: RefinementLoss | None, *, scored=False, siblings=False):
    head = LabelReadout(features=32, label_ids=(), count=4)
    labels = Labels(names=("A", "B", "C", "D"), variants=("{}",))
    layout = SegmentLayout.state_first_row(max_len=128, labels=labels,
                                           siblings=siblings, shared_state=2 if siblings else None)
    backbone = CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=4, mlp_features=64,
                                 max_seq_len=layout.max_len, loop=LOOP)
    return DecisionObjective(backbone, tokenizer=ByteTokenizer(), layout=layout, head=head,
                             refinement=refinement, pass_weights="mean" if scored else None,
                             specials=Specials(None, 10, 0, "\x00", 255))


@pytest.mark.parametrize(("share", "streams"), [(0., 1), (0.25, 1), (0.25, 4)])
def test_sampled_language_model_endpoints_follow_the_actual_decoder_outputs(share, streams):
    """A sampled walk's loss is its passes' cross entropies at their weights plus the term of its endpoints,
    its query deferred to the walk's chord or its shortcut's halves, memory lanes beside: none at one pass.
    A hyper-connected decoder's four streams a token are walked, chosen and queried as its tokens (row
    16547)."""
    loop = Loop(4, horizon=6, step_norm=False, sampler="spread",
                rule=ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=2))
    model = decoder(loop)
    if streams > 1:
        model = model.clone(hyper_connections=HyperConnections(hc_mult=streams))
    refining = LMObjective(model, 6, refinement=RefinementLoss(0.5, target="endpoints"),
                           pass_weights={"first": share}, token_accuracy=False)
    variables = moved_reads(refining.init(jax.random.key(0)), 7)
    tokens = {TEXT_KEY: ids(2, 7, seed=5)}
    at = step(2)

    def label(count):
        only = LMObjective(model.with_passes(count, exits=False), 6, token_accuracy=False)
        return ratio(only.loss(variables, tokens, at)[0]).total

    first = label(1)
    for count in (1, 3, 4):
        stats, aux = refining.loss(variables, {**tokens, LOOP_PASSES: jnp.int32(count)}, at)
        penalty = reported(aux)
        want = share * first + (1 - share) * label(count) + 0.5 * penalty.total
        assert_fp32_reduction_bound(float(ratio(stats).total), float(want), float(want), 2 * 6)
        if count == 1:
            assert float(penalty.total) == 0


def test_refinement_reads_the_chosen_pass_memory_at_each_spatial_site():
    root = _unet(Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(3), memory_lanes=2)))
    key = jax.random.key(4)
    images, noise = jax.random.normal(key, (1, 4, 4, 4)), jnp.asarray([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(9), (1, 3, 16)))
    variables = moved_reads(root.init(key, images, noise, conditioning=condition), 2)
    _, sown = root.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    ends = walks(sown)

    def query(site, anchor, z, tau, _store):
        return root.apply(variables, anchor, z, tau, condition.context, site=site, method="refined")

    time = jnp.asarray([0.5])
    for target, pick in (("last", None), ("best", jnp.array([1]))):
        stats = refinement_sums(query, ends, step(1), rows=1, query_times=time, model=root,
                                term=RefinementLoss(1., target=target), best=pick)
        expected = 0.0
        for site, walk in ends.items():
            end = walk.last if pick is None else jax.tree.map(lambda held: held[0], walk.estimates)
            # Halfway from the first pass's point (its lanes at zero) to the chosen one, lanes and total too.
            bank = jax.tree.map(lambda first, chosen: first + 0.5 * (chosen - first), walk.first, end)
            predicted = query(site, walk.anchor, bank, time, walk.store)
            assert isinstance(predicted, MemoryBank) and isinstance(end, MemoryBank)
            error = np.asarray(predicted.point, np.float64) - np.asarray(end.point, np.float64)
            expected += np.sum(np.square(error))
        assert expected > 0
        assert_fp32_reduction_bound(float(stats.errors[0]), float(expected), float(expected),
                                    sum(bank_point(walk.first).size for walk in ends.values()))


@pytest.mark.parametrize("target_mode", ["best", "endpoints"])
def test_a_decision_objectives_rows_each_take_their_term_at_their_questions_mass(target_mode):
    """A decision objective that refines numbers its windows' rows (its pack and `PackedRows`), so each row
    draws its own time, the same after an exact resume of a mixture read whole or streamed; its rows' terms
    join the label loss at the questions' mass, the label loss's numerator its own plus the weight times the
    rows' question-weighted term."""
    questions = {k: Choice("Team?", ["bill", "tech"]).wire() for k in ("team", "route")}
    examples = [{"state": f"ticket {i}", "questions": questions, "answers": {"team": i % 2, "route": 1}}
                for i in range(16)]

    counted = target_mode == "endpoints"
    refinement = RefinementLoss(0.5, target_passes=None if counted else 3, target=target_mode)
    refined = decision_objective(refinement, scored=True)
    plain = decision_objective(None, scored=True)
    members = [Memory(examples, identity=name, shard_rows=4).map(ParseExample()).named(name).repeat()
               for name in ("first", "second")]
    data = compile(mix(members, seed=3).batch(4), read="streamed" if counted else "memory", loading=READ,
                   objective=refined.data(), widths={"slots": {"questions": len(questions), "options": 2}},
                   resume="exact")
    names = []
    for rank in range(2):
        partition = DataPartition(rank, 2)
        reader, resumed = (data.train(partition) for _ in range(2))
        assert isinstance(reader, Checkpointable) and isinstance(resumed, Checkpointable)
        next(reader)
        resumed.set_state(reader.get_state())
        batch, again = next(reader), next(resumed)
        docs = np.asarray(batch[DOCUMENTS_FIELD])
        np.testing.assert_array_equal(again[DOCUMENTS_FIELD], docs)
        at = step(2)
        np.testing.assert_array_equal(times(at, 2, docs)[1], times(at, 2, again[DOCUMENTS_FIELD])[1])
        present = [tuple(pair) for window in docs for pair in window if pair[0] >= 0]
        assert len(set(present)) == len(present)
        names.append(set(present))
    assert names[0] and names[1] and names[0].isdisjoint(names[1])
    variables = moved_reads(plain.init(jax.random.key(0)), 15)
    at, inputs = step(2), refined._laid_out(batch)
    if counted:
        batch = {**batch, LOOP_PASSES: jnp.int32(2)}
    passes, _, _, captured = refined._pass_logits(variables, inputs, train=True, opened=[REFINEMENT],
                                                   loop_passes=batch.get(LOOP_PASSES))
    [walk] = walks(captured).values()
    if counted:
        assert walk.estimates is None
    # A loop of no memory lanes: each point its offsets alone.
    assert isinstance(walk.first, jax.Array) and isinstance(walk.last, jax.Array)
    def query(offset, tau):
        return refined.model.refined(variables, walk.anchor, offset, tau, inputs, train=True,
                                     rngs=query_rngs(at.key), progress=refined.progress(at))
    # Choose a real option that prefers the first pass on alternating documents and the last on the rest.
    first, last = (jax.nn.log_softmax(jnp.where(inputs.options, logits, -jnp.inf), axis=-1)
                   for logits in passes)
    gaps = np.asarray(first - last)
    gold = np.zeros_like(batch["targets"])
    wins = np.zeros((2, docs.shape[1] + 1), bool)
    asks = np.argwhere(np.asarray(batch["scored"]) > 0)
    for i, (row, question) in enumerate(asks):
        slots = np.flatnonzero(np.asarray(inputs.options)[row, question])
        gap = gaps[row, question, slots]
        choice = np.argmax(gap) if i % 2 == 0 else np.argmin(gap)
        gold[row, question, slots[choice]] = 1
        wins[row, batch["question_rows"][row, question]] = gap[choice] >= 0
    stats, aux = refined.loss(variables, {**batch, "targets": gold, "labels": gold.argmax(-1)}, at)
    winners = wins[asks[:, 0], np.asarray(batch["question_rows"])[tuple(asks.T)]]
    assert winners.any() and not winners.all()
    reach = walk.last if counted else query(walk.last, jnp.float32(1))
    segment = np.asarray(inputs.segments)
    target = np.where(np.take_along_axis(wins, segment, axis=1)[None, ..., None], walk.first, reach)
    tau = times(at, 2, docs)[0]
    point = walk.first + np.take_along_axis(tau, segment, axis=1)[None, ..., None] * (target - walk.first)
    g = query(point, tau)
    error = np.sum(np.square(np.asarray(g, np.float64) - target), axis=(0, -1))
    travel = np.sum(np.square(np.asarray(reach, np.float64) - np.asarray(walk.first)), axis=(0, -1))
    reference = sum(error[row, mask].sum() / travel[row, mask].sum() for row, question in asks
                    if (mask := segment[row] == batch["question_rows"][row, question]).any())
    term = reported(aux)
    assert_fp32_reduction_bound(float(term.total), reference, reference, int(np.prod(walk.first.shape)))
    label = stats.terms[0] if isinstance(stats, Weighted) else stats
    assert term.mass == len(asks) and ratio(label).mass == term.mass
    with pytest.raises(ValueError):
        decision_objective(RefinementLoss(1), siblings=True)
