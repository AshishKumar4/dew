"""A residual-read loop's refinement term (`dew.objectives.refinement`): one trainable query of the loop's
field at a drawn point of the walk the objective's own forward ran, each document's time drawn once by its id,
its term joined to the task's prediction by the mass the task scores it with."""

import dataclasses
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER
from reference_error import assert_computes_the_oracle, assert_fp32_reduction_bound, widened
from test_residual_reads import VOCAB, decoder, ids, moved_reads
from token_support import write_token_corpus

from dew.batch import DOCUMENTS_FIELD, TEXT_KEY, VALID_ROWS
from dew.data import Loading, presets
from dew.data.compile import compile
from dew.data.dataset import Checkpointable, DataPartition
from dew.data.sources import TokenFiles
from dew.layout import coordinates
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.looping import refined_point as point
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.objectives.base import Aux, Ratio, Step, Weighted
from dew.objectives.lm.objective import LMObjective
from dew.objectives.refinement import Ends, RefinementLoss, document_terms, refinement_terms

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
    terms = document_terms(g, x, y, jnp.asarray(owned), 3)
    np.testing.assert_array_equal(terms, np.array([2 / 20, 9 / 8, 2 / 32], np.float32))

    def summed(x, y, g):
        return jnp.sum(document_terms(g, x, y, jnp.asarray(owned), 3))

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
    found = refinement_terms(lambda site, anchor, at, tau: at + jnp.max(tau), {"": walk}, step(2), rows=2,
                             query_times=jnp.zeros((2, 3)), term=policy, best=best, **packed)
    np.testing.assert_array_equal(found, np.array([0, 1 / 25, 1, 1], np.float32))
    # A walk that drew one pass, whose first is its last, halts at neither however its scores tie: two passes
    # past it read the times the walk's second and third would, 0 then 1, adding one and two, so each
    # document's query at a quarter of the way to 3 (2) errs by one over its travel of nine. Read at time
    # one twice and halted, its term was none.
    drawn = Ends(start[0], start, start, total_passes=jnp.int32(1))
    found = refinement_terms(lambda site, anchor, at, tau: at + jnp.max(tau) + 1, {"": drawn}, step(2),
                             rows=2, query_times=jnp.full((2, 3), 0.25), best=jnp.zeros(4, jnp.int32),
                             term=RefinementLoss(1, target="endpoints", extra_target_passes=2), **packed)
    np.testing.assert_array_equal(found, np.full(4, 1 / 9, np.float32))


def walked_terms(first: np.ndarray, last: np.ndarray, segments: np.ndarray,
                 documents: np.ndarray) -> np.ndarray:
    """`refinement_terms` of one site's walk (`first`, `last`, `[1, rows, S, D]`) laid out by `segments`
    (`[rows, S]`, from 1, 0 at filler) naming `documents` (`DOCUMENTS_FIELD`), its field a fixed elementwise
    function of the point and the time, as one forward's query is of each place's."""
    ends = {"": Ends(jnp.zeros(first.shape[1:]), jnp.asarray(first), jnp.asarray(last))}

    def query(_site, anchor, at, tau):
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

    from dew.objectives.base import TEACHER
    from dew.objectives.distillation import DistillationObjective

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
    from dew.batch import freeze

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


@pytest.mark.parametrize("floor", [0.25, 0.05])
def test_normalized_probability_weights_keep_refinement_mass_and_distillation_weight(floor):
    """With `ProbabilityWeights(normalized=True)` and `RefinementLoss`, document refinement masses match the
    prediction's effective target mass across constant-floor weights, nonuniform weights, uneven microbatches,
    and distillation student weighting (row 17952)."""
    from dew.objectives.distillation import DistillationObjective, prediction_of
    from dew.objectives.lm import ProbabilityWeights

    rows = ids(4, 13, seed=11).at[1, 5:].set(0).at[3, 10:].set(0)
    roundings = 10_000
    with jax.enable_x64(new_val=True):
        model = decoder(LOOP).clone(dtype=jnp.float64)
        base_vars = widened(moved_reads(
            LMObjective(model, 12, pad_id=0, ema_decay=None).init(jax.random.key(0)), 10))
        weighing = ProbabilityWeights(floor=floor, normalized=True)
        plain = LMObjective(model, 12, pad_id=0, ema_decay=None, token_weights=weighing)
        ref_obj = LMObjective(model, 12, pad_id=0, ema_decay=None, token_weights=weighing,
                              refinement=RefinementLoss(0.5))

        def scalar_with_ref(variables):
            stats, aux = ref_obj.loss(variables, {TEXT_KEY: rows}, step(4))
            loss, _ = ref_obj.reduce_loss(stats)
            return loss, (prediction_of(stats), reported(aux))

        def scalar_task_plus_reported(variables):
            p_stats, _ = plain.loss(variables, {TEXT_KEY: rows}, step(4))
            _, r_aux = ref_obj.loss(variables, {TEXT_KEY: rows}, step(4))
            p_loss, _ = plain.reduce_loss(p_stats)
            r_mean, _ = reported(r_aux).mean()
            return p_loss + 0.5 * r_mean

        (loss, (pred_ratio, ref_ratio)), grad_got = jax.value_and_grad(
            scalar_with_ref, has_aux=True)(base_vars)
        expected_loss, grad_exp = jax.value_and_grad(scalar_task_plus_reported)(base_vars)
        assert_computes_the_oracle(np.asarray(ref_ratio.mass), np.asarray(pred_ratio.mass),
                                   "refinement mass", roundings=roundings)
        assert_computes_the_oracle(np.asarray(loss), np.asarray(expected_loss),
                                   "weighted refinement loss", roundings=roundings)
        for (path, got_leaf), exp_leaf in zip(jax.tree_util.tree_leaves_with_path(grad_got),
                                              jax.tree.leaves(grad_exp), strict=True):
            assert_computes_the_oracle(np.asarray(got_leaf), np.asarray(exp_leaf),
                                       f"refinement gradient at {jax.tree_util.keystr(path)}",
                                       roundings=roundings)

        parts = [prediction_of(ref_obj.loss(base_vars, {TEXT_KEY: rows[jnp.asarray(p)]},
                                            step(len(p), places=p, count=4))[0])
                 for p in ([0, 1], [2, 3])]
        assert float(parts[0].mass) != float(parts[1].mass)
        pooled_loss, _ = Ratio.pooled(parts).mean()
        assert_computes_the_oracle(np.asarray(pooled_loss), np.asarray(loss),
                                   "pooled microbatch refinement loss", roundings=roundings)

        teacher = LMObjective(model.clone(), 12, pad_id=0, ema_decay=None)
        joint = widened(DistillationObjective(ref_obj, teacher, alpha=0.4).init(jax.random.key(2)))
        joint = {**joint, "params": base_vars["params"]}
        # Gated by each target's probability too, the refinement term keeps its own mass, apart from the
        # gated cross entropy's (row 19305: joined to it, a gate g scaled it by 1/g).
        for gate in ("none", "probability"):
            dist_plain = DistillationObjective(plain, teacher, alpha=0.4, ce_gate=gate)
            dist_ref = DistillationObjective(ref_obj, teacher, alpha=0.4, ce_gate=gate)
            d_plain_loss, _ = dist_plain.scalar_loss(joint, {TEXT_KEY: rows}, step(4))
            d_ref_stats, d_ref_aux = dist_ref.loss(joint, {TEXT_KEY: rows}, step(4))
            d_ref_loss, _ = dist_ref.reduce_loss(d_ref_stats)
            d_ref_mean, _ = reported(d_ref_aux).mean()
            assert_computes_the_oracle(np.asarray(d_ref_loss - d_plain_loss),
                                       np.asarray(0.6 * 0.5 * d_ref_mean),
                                       f"distillation refinement term, gate {gate}", roundings=roundings)
        if floor == 0.05:
            _check_best_pass_normalized_ranking(roundings)


def _check_best_pass_normalized_ranking(roundings: int) -> None:
    """Rows 18769 & 18848: `RefinementLoss(target="best")` under `ProbabilityWeights(normalized=True)` ranks
    each candidate pass through the LM objective's `_refined` path by its own effective weights and
    denominator rather than shared mixture `mass_weights` (reverts of `_refined` plumbing fail here)."""
    from dew.objectives.lm import ProbabilityWeights
    from dew.objectives.refinement import refinement_terms, walks

    best_model = decoder(LOOP)
    best_obj = LMObjective(best_model, 2, pad_id=0, pass_weights=(0.5, 0.5),
                           token_weights=ProbabilityWeights(0.05, normalized=True),
                           refinement=RefinementLoss(0.5, target="best"))
    best_vars = widened(moved_reads(best_obj.init(jax.random.key(18848)), 15))
    small_rows = jnp.asarray([[1, 2, 3]], jnp.int32)
    # Collect pass-0 and pass-1 hidden states from the real looped backbone and solve `lm_head` so pass 0
    # gets exact token CEs [0.1, 4.0] (normalized 0.304, shared-mix 0.900) and pass 1 gets [1.0, 1.0]
    # (normalized 1.000, shared-mix 0.845): per-pass normalized ranking picks pass 0, shared-mix picks 1.
    last_h, sown_exits = best_obj._scored_trunk(best_model).apply(
        best_vars, small_rows[:, :-1], train=False, mutable=["exits"], method="hidden_states")
    exit_states = (*best_obj._looped().exit_passes(sown_exits).states, last_h)
    assert len(exit_states) == 2
    h_mat = np.concatenate([np.asarray(s[0], np.float64) for s in exit_states], axis=0)
    vocab_sz = best_model.vocab_size
    target_logits = np.zeros((4, vocab_sz), np.float64)
    for row_i, (tok, ce) in enumerate(((2, 0.1), (3, 4.0), (2, 1.0), (3, 1.0))):
        target_logits[row_i, tok] = np.log((vocab_sz - 1) / (np.exp(ce) - 1.0))
    solved_w, *_ = np.linalg.lstsq(h_mat, target_logits, rcond=None)
    best_vars = {**best_vars, "params": {
        **best_vars["params"],
        "lm_head": {**best_vars["params"]["lm_head"],
                    "kernel": jax.tree.map(lambda leaf: jnp.asarray(solved_w, leaf.dtype),
                                           best_vars["params"]["lm_head"]["kernel"])},
    }}
    st = step(1, seed=18848)
    _, best_aux = best_obj.loss(best_vars, {TEXT_KEY: small_rows}, st)
    got_ref, _ = reported(best_aux).mean()
    # Compare against the exact trajectories for `best=[0]` (normalized) vs `best=[1]` (shared mix).
    scores_b = best_obj.token_scores(best_vars, small_rows, train=True, exits=True, refinement=True)
    assert scores_b.exits is not None and scores_b.refinement is not None
    assert_computes_the_oracle(np.asarray(scores_b.exits[0][0]), np.asarray([0.1, 4.0]),
                               "pass 0 token CEs", roundings=roundings)
    assert_computes_the_oracle(np.asarray(scores_b.losses[0]), np.asarray([1.0, 1.0]),
                               "pass 1 token CEs", roundings=roundings)
    _, drawn_q, _ = best_obj._query(best_vars, best_obj._text({TEXT_KEY: small_rows}),
                                    {TEXT_KEY: small_rows}, st)
    q_times, docs_q, segs_q = drawn_q

    def field_fn(_site, anchor, at, tau):
        return best_obj._scored_trunk(best_model).apply(
            best_vars, anchor, at, tau, small_rows[:, :-1], train=True, method="refined")

    real_b = jnp.ones((1, 2), bool)
    ref_pass0 = refinement_terms(field_fn, walks(scores_b.refinement), st, rows=1, documents=docs_q,
                                 segments=segs_q, real=real_b, query_times=q_times,
                                 term=best_obj.refinement, model=best_model,
                                 best=jnp.asarray([0], jnp.int32))[0]
    ref_pass1 = refinement_terms(field_fn, walks(scores_b.refinement), st, rows=1, documents=docs_q,
                                 segments=segs_q, real=real_b, query_times=q_times,
                                 term=best_obj.refinement, model=best_model,
                                 best=jnp.asarray([1], jnp.int32))[0]
    assert float(ref_pass1) > 0.0, (ref_pass0, ref_pass1)
    with pytest.raises(AssertionError):
        assert_computes_the_oracle(np.asarray(got_ref), np.asarray(ref_pass1),
                                   "target='best' must not pick pass 1", roundings=roundings)
    assert_computes_the_oracle(np.asarray(got_ref), np.asarray(ref_pass0),
                               "target='best' normalized pass selection", roundings=roundings)


@pytest.mark.mesh(devices=2)
def test_the_term_costs_one_query_of_the_field():
    """Teacher continuations reuse block matrices. Frozen whole matrices never move. The reads' own tables
    (`pass_rules.read_scope`) sum their gradients once a program that reads them, the walk's passes and the
    field's query each (`sharding.Replicas`, row 19614), never once a layer a pass."""
    batch = {TEXT_KEY: np.asarray(ids(2, 13, seed=7))}
    refined, plain = lm(RefinementLoss(1.0)), lm()
    query = 3 * plain.model.refined_flops(plain.real_lengths(batch))
    assert refined.training_flops(None, batch) == plain.training_flops(None, batch) + query

    from flax import linen as nn
    from sharded import between_devices

    from dew.batch import FROZEN, freeze, unboxed
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.loop_gathering import handed_copies
    from dew.nn.pass_rules import read_scope
    from dew.nn.protocols import GATHERED_COPY
    from dew.nn.sharding import placing
    from dew.training import MeshSpec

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


def test_a_packed_batch_that_names_no_documents_is_refused():
    """Rows packing several documents that name none would share a time a row: the term refuses them, naming
    the pack that numbers them."""
    objective = lm(RefinementLoss(1.0))
    variables = objective.init(jax.random.key(0))
    segments = jnp.array([[1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0], [1] * 12 + [0]], jnp.int32)
    laid = coordinates(segments=segments, max_segments=2, right_padded=True)
    with pytest.raises(ValueError):
        objective.loss(variables, {TEXT_KEY: ids(2, 13), "text_coordinates": laid}, step(2))


def documents_store(root: Path, count: int, long: int = 3) -> str:
    """A token store whose document i is the value i + 1 three times, closed by 0, so a window's values name
    the documents it holds; every fifth `long` times, so a window of 8 cuts it into pieces."""
    stream = np.concatenate([np.asarray([index + 1] * (long if index % 5 == 4 else 3) + [0], np.uint16)
                             for index in range(count)])
    return write_token_corpus(root, stream, vocab_size=256, eos_id=0, tokenizer="byte").train


def numbered_chain(url: str, seq_len: int, pack: str = "first-fit"):
    """A token store's documents packed by `pack`, numbered, into rows of `seq_len` inputs."""
    return TokenFiles(url).pipe(presets.lm, None, seq_len=seq_len, batch=None, pack=pack, bins=2,
                                numbered=True)


def numbered_windows(url: str, seq_len: int, pack: str = "first-fit", read: str = "memory"):
    """`numbered_chain`'s rows read in order, two a batch."""
    return compile(numbered_chain(url, seq_len, pack).batch(2), read=read, loading=READ).train


def named(batches) -> list[dict[int, int]]:
    """Each row of `batches` as its documents by id, each named by its tokens' value."""
    rows = []
    for batch in batches:
        laid, documents_of = batch["text_coordinates"], batch[DOCUMENTS_FIELD]
        for text, segments, documents in zip(batch["text"], laid.segments, documents_of, strict=True):
            held = {}
            for slot, (high, low) in enumerate(np.asarray(documents)):
                if high >= 0:
                    value = int(np.asarray(text)[np.asarray(segments) == slot + 1][0])
                    held[(int(high) << 32) | (int(low) & 0xFFFFFFFF)] = value
            rows.append(held)
    return rows


def test_a_numbered_packs_published_generation_reads_as_its_chain_does(tmp_path):
    """A numbered pack's chain published (its unbatched rows, `publish`), and read back through the same
    preset with the generation as its cache: its documents' ids are stamped inside the cached prefix, so the
    generation stands for that prefix and its packing plan for the pack, and the rows name the documents the
    uncached chain's do (a stamp after the cache left the generation refused)."""
    from dew.data.cache import Cache
    from dew.data.compile import publish

    url = documents_store(tmp_path / "store", 12)
    generation = publish(numbered_chain(url, 8), Cache(str(tmp_path / "cache")), read="indexed")
    cached = TokenFiles(url).pipe(presets.lm, None, seq_len=8, batch=None, pack="first-fit", bins=2,
                                  numbered=True, cache=generation)
    rows = compile(cached.batch(2), read="memory", loading=READ).train(DataPartition())
    assert named(itertools.islice(rows, 4)) == named(itertools.islice(
        numbered_windows(url, 8)(DataPartition()), 4))


@pytest.mark.parametrize("pack, read", [("first-fit", "memory"), ("first-fit", "streamed"),
                                        ("concat", "memory")])
def test_a_numbered_packs_documents_keep_their_ids_however_packed_and_resumed(tmp_path, pack, read):
    """A numbered pack names each window's documents by their source positions, a first-fit pack's as a
    concatenating one's, a memory read's as a streamed one's: the same document has the same id whether rows
    hold 8 inputs or 16, every piece of a document cut longer than a window by the document's one id, and a
    read resumed from a saved position names the documents it reads as the uninterrupted read does."""
    url = documents_store(tmp_path / "store", 30, long=12)
    narrow = named(itertools.islice(numbered_windows(url, 8, pack, read)(DataPartition()), 8))
    wide = named(itertools.islice(numbered_windows(url, 16, pack, read)(DataPartition()), 4))
    by_value: dict[int, set[int]] = {}
    for row in (*narrow, *wide):
        for ident, value in row.items():
            by_value.setdefault(value, set()).add(ident)
    assert all(idents == {value - 1} for value, idents in by_value.items()), by_value
    assert any(value % 5 == 0 for value in by_value), "no long document was read"

    stopped = numbered_windows(url, 8, pack, read)(DataPartition())
    first = named(itertools.islice(stopped, 3))
    resumed = numbered_windows(url, 8, pack, read)(DataPartition())
    assert isinstance(stopped, Checkpointable) and isinstance(resumed, Checkpointable)
    resumed.set_state(stopped.get_state())
    assert first + named(itertools.islice(resumed, 5)) == narrow


def test_pieces_reaching_a_numbered_pack_out_of_order_keep_their_documents_ids():
    """Pieces that reach a numbered pack interleaved (A's first, B's, then A's second, as a window shuffle
    after the cut delivers them) each keep the id their document was stamped with, never one inferred from
    the order they come in; a document stamped with none is refused, naming the step that stamps them."""
    import grain.python as pygrain

    from dew.data.packing import numbering, packed_documents
    from dew.data.pipeline import DOCUMENT_ID, Pack

    def piece(value: int, ident: int) -> dict:
        return {"text": np.full(3, value, np.int32), DOCUMENT_ID: ident}

    stage = Pack(8, policy="first-fit", bins=1, numbered=True, fields=("text",))
    interleaved = [piece(1, 70), piece(2, 90), piece(1, 70)]
    stage, identify, named = numbering(stage)
    assert identify is not None and named is not None
    laid = pygrain.MapDataset.source(interleaved).map(identify).to_iter_dataset()
    rows = [named(window) for window in packed_documents(laid, stage)]
    found: dict[int, set[int]] = {}
    for row in rows:
        for slot, (high, low) in enumerate(np.asarray(row[DOCUMENTS_FIELD])):
            if high >= 0:
                value = int(np.asarray(row["text"])[np.asarray(row["text_segment_ids"]) == slot + 1][0])
                found.setdefault(value, set()).add((int(high) << 32) | (int(low) & 0xFFFFFFFF))
    assert found == {1: {70}, 2: {90}}, found
    bare = pygrain.MapDataset.source([{"text": np.ones(3, np.int32)}]).to_iter_dataset()
    with pytest.raises(ValueError):
        list(bare.map(identify))


def test_a_mixtures_raw_records_pass_its_namespacing_unchanged():
    """A mixture member's rows that are no mappings (raw records a step decodes after the mix), and mappings
    naming no document, pass the member's namespacing as they are."""
    import grain.python as pygrain

    from dew.data.pipeline import Pipeline, namespaced

    rows = [b"\x01raw", {"text": [1, 2]}]
    assert list(namespaced(pygrain.MapDataset.source(rows), (3,))) == rows

    from dew.data import from_grain
    from dew.data.pipeline import mix

    class Decode(pygrain.MapTransform):
        def map(self, raw):
            return {"byte": raw[0]}

    def indexed(index, row):
        return {"id": np.int64(index), **row}

    parts = [Pipeline(from_grain(pygrain.MapDataset.source([b"x", b"x"]), identity=name), name=name)
             for name in ("left", "right")]
    chain = mix(parts).map(Decode(), identity="decode@1").map_with_index(indexed, identity="index@1")
    batch = next(compile(chain.batch(4), read="indexed", loading=READ).train(DataPartition()))
    np.testing.assert_array_equal(batch["byte"], [120] * 4)
    assert len(set(batch["id"])) == 4


def test_two_mixed_corpora_never_name_one_document_alike(tmp_path):
    """Two corpora mixed, each numbering its documents from 0, name them under their keys apart: no id names
    documents of both, and each corpus's documents keep one id each however often read."""
    from dew.data.pipeline import mix

    stores = [documents_store(tmp_path / name, 20) for name in ("a", "b")]
    chain = mix([numbered_chain(url, 8).repeat() for url in stores], weights=[1.0, 1.0])
    rows = named(itertools.islice(compile(chain.batch(2), read="memory", loading=READ).train(DataPartition()),
                                  10))
    owners: dict[int, set[int]] = {}
    for row in rows:
        for ident, value in row.items():
            owners.setdefault(ident, set()).add(value)
    assert all(len(values) == 1 for values in owners.values()), owners
    # Both corpora's document 0 (value 1) were read, under two ids.
    assert len([ident for ident, values in owners.items() if values == {1}]) == 2, owners


def test_a_documents_time_is_drawn_once_by_its_id_and_replayed_from_a_tape():
    """`Step.sample` over documents draws each document's value by its id alone, the same in any row and
    slot, its id's two halves both read (two ids sharing a low half draw apart); a slot of no document
    draws too, and a step reading a tape of the draws takes the tape's."""
    from dew.objectives.base import Recorder

    def uniform(key):
        return jax.random.uniform(key, (), jnp.float32)

    laid = jnp.asarray(np.stack([halves(5, 2**32 + 5), halves(2**32 + 5, -1)]))
    at = step(2)
    drawn = np.asarray(at.sample("times", uniform, rows=2, documents=laid))
    assert drawn[0, 1] == drawn[1, 0] and drawn[0, 0] != drawn[0, 1]
    recorder = Recorder()
    recorded = Step(at.step, at.key, None, example_key=at.example_key, example_index=at.example_index,
                    example_count=2, recorder=recorder)
    np.testing.assert_array_equal(recorded.sample("times", uniform, rows=2, documents=laid), drawn)
    taped = Step(at.step, jax.random.key(99), None, example_index=at.example_index, example_count=2,
                 tape=recorder.tape(2))
    np.testing.assert_array_equal(taped.sample("times", uniform, rows=2, documents=laid), drawn)


def masked_diffusion(refinement: RefinementLoss | None):
    from dew.diffusion.discrete import MDLM
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.diffusion import MaskedDiffusionObjective

    model = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                 "causal": False, "loop": LOOP})
    return MaskedDiffusionObjective(model, MDLM(mask_id=VOCAB - 1)(), 12, ema_decay=None,
                                    refinement=refinement)


def dit_diffusion(refinement: RefinementLoss | None):
    from dew.diffusion.presets import Flow
    from dew.inputs import Field, InputSpec
    from dew.nn.backbones import SimpleDiT
    from dew.objectives.diffusion import DiffusionObjective
    from dew.sampling import Euler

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


def test_a_filled_rows_document_carries_no_mass_and_a_model_of_no_walk_is_refused():
    """A masked diffusion batch's filled row (`VALID_ROWS`) weighs its term at nothing, as its ELBO does: the
    term is its real row's alone, whatever the filled row holds. A supervised objective over a model that runs
    no residual-read walk refuses its refinement term, rather than train without it."""
    from flax import linen as nn

    from dew.batch import VALID_ROWS
    from dew.inputs import Field, InputSpec
    from dew.objectives.supervised import Supervised

    objective = masked_diffusion(RefinementLoss(1.0))
    variables = moved_reads(objective.init(jax.random.key(0)), 18)
    rows = ids(2, 12, seed=19)
    # The filled row holding other tokens changes nothing of the term, bit for bit.
    terms = [reported(objective.loss(variables, {TEXT_KEY: rows.at[1].set(other),
                                                 VALID_ROWS: np.array([True, False])}, step(2))[1])
             for other in (rows[1], ids(1, 12, seed=29)[0])]
    np.testing.assert_array_equal(terms[0].total, terms[1].total)
    np.testing.assert_array_equal(terms[0].mass, terms[1].mass)

    def squared(outputs, batch):
        return jnp.sum(jnp.square(outputs - batch["y"]), axis=-1)

    plain = Supervised(nn.Dense(2), squared, inputs=InputSpec(Field("x", (3,))),
                       refinement=RefinementLoss(1.0))
    held = plain.init(jax.random.key(0))
    with pytest.raises(ValueError):
        plain.loss(held, {"x": jnp.ones((2, 3)), "y": jnp.zeros((2, 2))}, step(2))
    supervised = Supervised(decoder(LOOP), squared, inputs=InputSpec(Field("x", (12,))), mode="train",
                            refinement=RefinementLoss(1))
    tree = moved_reads(supervised.init(jax.random.key(0)), 18)
    batch = {"x": rows, "y": jnp.zeros((2, 12, VOCAB))}
    _, units = supervised.scored_units(tree, batch, step(2))
    for i, unit in enumerate(units):
        one = {name: value[i:i + 1] for name, value in batch.items()}
        want = supervised.loss(tree, one, step(1, places=[i], count=2))[0].total
        assert_fp32_reduction_bound(float(unit), float(want), float(want), rows.size)


def test_a_decision_windows_rows_take_ids_their_units_give_them_however_packed():
    """A numbered decision window names each row (`row_documents`): a unit of one row by its packer
    document's id, a unit of several by that id and the row's place in it, so the same unit's row has one id
    in whatever window and slot it lands, and two rows of a unit differ."""
    from dew.decision.rows import row_documents

    units = np.array([1, 1, 1, 2, 2, 2, 2, 0])
    inner = np.array([0, 0, 1, 0, 0, 0, 0, 0])
    segments = np.array([1, 1, 2, 3, 3, 3, 3, 0])
    element = {DOCUMENTS_FIELD: halves(40, 2**40 + 1), "row": inner}
    named = row_documents(element, units, segments, 4)
    # The same units laid in the other order, the second unit's rows first.
    moved = row_documents({DOCUMENTS_FIELD: halves(2**40 + 1, 40), "row": np.array([0, 0, 0, 0, 0, 0, 1, 0])},
                          np.array([1, 1, 1, 1, 2, 2, 2, 0]), np.array([1, 1, 1, 1, 2, 2, 3, 0]),
                          4)
    assert named[3].tolist() == [-1, -1] and len({tuple(row) for row in named[:3]}) == 3
    assert {tuple(row) for row in named[:3]} == {tuple(row) for row in moved[:3]}
    alone = row_documents({DOCUMENTS_FIELD: halves(40, 2**40 + 1)}, units, units, 4)
    np.testing.assert_array_equal(alone[:2], halves(40, 2**40 + 1))


def decision_objective(refinement: RefinementLoss | None, *, scored=False, siblings=False):
    from dew.data.text import ByteTokenizer
    from dew.decision import DecisionObjective, Specials
    from dew.decision.head import LabelReadout
    from dew.decision.layout import Labels, SegmentLayout
    from dew.nn.backbones.causal_transformer import CausalTransformer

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
    from dew.batch import LOOP_PASSES
    from dew.nn.hyper_connections import HyperConnections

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


@pytest.mark.parametrize("share", [0.25, 0.9])
def test_first_and_output_passes_keep_their_weights_at_every_drawn_depth(share):
    from dew.objectives.passes import PassWeights, weighed

    weights = PassWeights.of({"first": share})
    values = jnp.asarray([2., 11., 17., 31.])

    def loss(x, count):
        ran = tuple(j < count - 1 for j in range(len(x) - 1))
        exits = (*(jnp.where(active, x[j], -9.) for j, active in enumerate(ran)), x[count - 1])
        return weighed(weights.ran(ran, x.dtype), exits)

    score = jax.jit(jax.value_and_grad(loss))
    for count in (1, 2, 3, 4):
        grad = np.zeros(4, np.float32)
        if count == 1:
            grad[0] = 1
        else:
            grad[0], grad[count - 1] = share, 1 - share
        got, slopes = score(values, jnp.int32(count))
        np.testing.assert_array_equal(slopes, grad)
        expected = float(np.dot(np.asarray(values, np.float64), grad))
        assert_fp32_reduction_bound(float(got), expected, expected, 4)
        static = weights.over(count)
        if count == 1:
            assert static is None
        else:
            np.testing.assert_array_equal(np.asarray(static, np.float32), grad[:count])


def test_shortcut_loss_selects_local_chords_and_detaches_the_saved_memory():
    from dew.nn.pass_rules import MemoryBank
    from dew.objectives.refinement import refinement_sums, walks

    # One window, four documents: first half, second half, ordinary chord, and a halted endpoint.
    docs = jnp.asarray(halves(31, 7, 12, 4)[None])
    segments = jnp.arange(1, 5)[None]
    at = jnp.asarray([[0., 0.25, 0.75, 0.25, 0.75]])
    run = dataclasses.replace(step(1), tape={
        "refinement shortcut mode": jnp.asarray([[True, True, False, True]])})
    # A midpoint inside the walk, its chord's time its own (row 16523: the loop's sampler reads none of it).
    mid_time = 0.25
    model = decoder(Loop(5, step_norm=False,
                         rule=ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=1)))
    term = RefinementLoss(1., target="endpoints")
    first = jnp.ones((1, 1, 4, 1), jnp.float32)

    def sums(scale, midpoint):
        # Each point whole, as the forward sows it: the first pass's lanes at zero and its offsets' total
        # pending, as a first pass leaves them.
        held = {"anchor": first[0] * 0,
                "first": MemoryBank(first, jnp.zeros_like(first, jnp.bfloat16), first),
                "last": MemoryBank(first * 9, (first * 5).astype(jnp.bfloat16), first[:1] * 9),
                "mid": MemoryBank(midpoint.astype(jnp.bfloat16), (midpoint + 1).astype(jnp.bfloat16),
                                  midpoint[:1]),
                "mid_step": jnp.int32(2), "mid_time": jnp.float32(mid_time), "total_passes": jnp.int32(5)}
        captured = walks({k: (v,) for k, v in held.items()})

        def query(site, anchor, bank, when):
            predicted = scale * (bank.point + bank.lanes + (when.tau + when.step)[None, ..., None])
            return bank._replace(point=predicted)

        return refinement_sums(query, captured, run, rows=1, documents=docs, segments=segments,
                               query_times=at, term=term, model=model, best=jnp.asarray([1, 1, 1, 0])).errors

    # The first pass leaves its lanes at zero, which the first half and the halted endpoint read, the chord a
    # quarter of the way to the last lanes' 5.
    g = np.asarray([1.5, 7.5 + mid_time, 5.5, 2.75], np.float32)
    residual = g - np.asarray([3., 9., 9., 1.])
    np.testing.assert_array_equal(sums(1., first * 3), residual**2)
    slope, teacher = jax.grad(lambda s, m: jnp.sum(sums(s, m)), argnums=(0, 1))(1., first * 3)
    assert float(slope) == float(np.sum(2 * g * residual))
    np.testing.assert_array_equal(teacher, np.zeros_like(first))


def test_refinement_reads_the_chosen_pass_memory_at_each_spatial_site():
    from test_residual_reads import _unet

    from dew.nn.inputs import DenoisingCondition
    from dew.nn.pass_rules import MemoryBank, bank_point
    from dew.nn.protocols import REFINEMENT
    from dew.objectives.refinement import refinement_sums, walks

    root = _unet(Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(3), memory_lanes=2)))
    key = jax.random.key(4)
    images, noise = jax.random.normal(key, (1, 4, 4, 4)), jnp.asarray([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(9), (1, 3, 16)))
    variables = moved_reads(root.init(key, images, noise, conditioning=condition), 2)
    _, sown = root.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    ends = walks(sown)

    def query(site, anchor, z, tau):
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
            predicted = query(site, walk.anchor, bank, time)
            assert isinstance(predicted, MemoryBank) and isinstance(end, MemoryBank)
            error = np.asarray(predicted.point, np.float64) - np.asarray(end.point, np.float64)
            expected += np.sum(np.square(error))
        assert expected > 0
        assert_fp32_reduction_bound(float(stats.errors[0]), float(expected), float(expected),
                                    sum(bank_point(walk.first).size for walk in ends.values()))


def test_refinement_on_a_memory_mixture_keeps_stable_rows_through_exact_resume():
    from contextlib import closing

    from dew.data import Memory, mix
    from dew.decision import Choice, Example, decisions

    objective = decision_objective(RefinementLoss(0.5))
    examples = [Example(f"ticket {i}", {"team": Choice("Which?", ["a", "b"])}, {"team": i % 2})
                for i in range(12)]
    members = [Memory([{"example": ex} for ex in part]).pipe(decisions)
               for part in (examples[:6], examples[6:])]
    chain = mix(members, seed=1).batch(2)
    data = compile(chain, objective=objective.data(), read="memory", loading=READ, resume="exact")
    with closing(data.train(DataPartition())) as original, closing(data.train(DataPartition())) as restored:
        batch = next(original)
        restored.set_state(original.get_state())
        np.testing.assert_array_equal(next(restored)[DOCUMENTS_FIELD], next(original)[DOCUMENTS_FIELD])
    variables = moved_reads(objective.init(jax.random.key(0)), 15)
    result = reported(objective.loss(variables, batch, step(2))[1])
    assert float(result.mass) > 0 and np.isfinite(float(result.total))


def test_a_decision_rows_id_is_its_questions_however_its_options_are_drawn():
    """An ordinary example and two siblings from one record take distinct IDs before their options shuffle."""
    from decision_support import decision_rows

    from dew.decision import Choice, Example, GroupedExamples

    team = Choice("Which team?", ["billing", "technical", "sales", "legal"])
    a = Example("charged twice", {"team": team}, {"team": 0})
    b = Example("site down", {"team": team}, {"team": 1})
    objective = decision_objective(RefinementLoss(0.5)).data()
    batches = [next(decision_rows([a, GroupedExamples((a, b))], 3, objective=objective, seed=seed)
                    .train(DataPartition())) for seed in range(8)]
    assert len({np.asarray(batch[objective.pack.fields[0]]).tobytes() for batch in batches}) > 1
    ids = [sorted(tuple(pair) for row in batch[DOCUMENTS_FIELD] for pair in row if pair[0] >= 0)
           for batch in batches]
    assert len(set(ids[0])) == 3 and all(named == ids[0] for named in ids)


@pytest.mark.parametrize("target_mode", ["best", "endpoints"])
def test_a_decision_objectives_rows_each_take_their_term_at_their_questions_mass(target_mode):
    """A decision objective that refines numbers its windows' rows (its pack and `PackedRows`), so each row
    draws its own time; its rows' terms join the label loss at the questions' mass, the label loss's
    numerator its own plus the weight times the rows' question-weighted term."""
    from dew.data import Memory
    from dew.data.pipeline import mix
    from dew.decision import Choice
    from dew.decision.data import ParseExample
    from dew.nn.protocols import REFINEMENT
    from dew.objectives.refinement import query_rngs, times, walks

    questions = {k: Choice("Team?", ["bill", "tech"]).wire() for k in ("team", "route")}
    examples = [{"state": f"ticket {i}", "questions": questions, "answers": {"team": i % 2, "route": 1}}
                for i in range(16)]
    from dew.batch import LOOP_PASSES

    counted = target_mode == "endpoints"
    refinement = RefinementLoss(0.5, target_passes=None if counted else 3, target=target_mode)
    refined = decision_objective(refinement, scored=True)
    plain = decision_objective(None, scored=True)
    members = [Memory(examples, identity=name, shard_rows=4).map(ParseExample()).named(name).repeat()
               for name in ("first", "second")]
    data = compile(mix(members, seed=3).batch(4), read="streamed", loading=READ,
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
