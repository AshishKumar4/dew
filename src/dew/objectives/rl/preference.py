"""Direct preference optimization over chosen and rejected completions.

A `DPOObjective` scores tokens as `LMObjective` does (`TokenScorer`), and its
loss is the preference term from `dew.rl`: policy and reference log-probabilities
as negated per-token cross entropies, summed over each half's completion tokens,
through `preference_logsigmoid_terms`, averaged over pairs. The reference is the objective's own
frozen tree, `step.ema` at unit decay, so the run carries no second model.
Batches hold windows of packed pairs (`dew.data.preferences`): each pair one document, its halves'
shared prompt once with each half's rest continuing it (`dew.layout.Forks`), so a prompt is computed once
for both halves and several pairs fill a window; each pair's halves are summed apart (`PAIRS_KEY`,
`HALVES_KEY`), so shuffling or packing never fuses two pairs.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from dew.artifacts import TokenScores
from dew.batch import COORDINATES_FIELD, VALID_ROWS, Batch, Variables, loop_passes_given
from dew.data.preferences import (
    DOCUMENTS_KEY,
    HALVES_KEY,
    IDS_KEY,
    MASK_KEY,
    PAIRS_KEY,
    PARENTS_KEY,
    POSITIONS_KEY,
    REAL_KEY,
    window_shape,
)
from dew.inputs import Field, InputSpec
from dew.layout import Coordinates, Forks, coordinates, scored_targets, window_predecessors
from dew.mesh import anchor_mesh_scope, explicit_placement, mesh_axes, spec_partitions, sums_taken
from dew.nn.flops import document_fork_lengths, forked_flops
from dew.nn.inspection import watched_positions
from dew.nn.scatter import slice_sequence
from dew.nn.sharding import placed_alike, reductions_dropped, whole_along
from dew.objectives.base import Aux, EMASpec, Objective, Pooled
from dew.objectives.routing import ExpertBalance
from dew.rl.surrogate import preference_logsigmoid_terms

from ..lm.objective import TokenScorer


def window_coordinates(batch, finals: int, pairs: int = 1) -> Coordinates | None:
    """A batch's windows laid out as the model reads them: each pair's documents, each token at its own
    half's place, a half's rest continuing the prompt it shares (`dew.data.preferences`), each half's
    final id in the windows' tail of `finals` (`Coordinates.finals`); halves laid out whole
    (`share=False`, no `PARENTS_KEY`) are documents of their own; a window of one half (no
    `DOCUMENTS_KEY`) is a plain row, its half first and padding after, None, as a model that reads one
    document a row takes it. A window holds at most `pairs` pairs, each prompt shared one document its
    halves continue (`Forks.held`)."""
    if DOCUMENTS_KEY not in batch:
        return None
    real = jnp.asarray(batch[REAL_KEY]) > 0
    positions = jnp.asarray(batch[POSITIONS_KEY], jnp.int32)
    held = batch.get(PARENTS_KEY)
    documents = jnp.asarray(batch[DOCUMENTS_KEY], jnp.int32)
    laid = replace(coordinates(segments=documents, valid=real, positions=positions,
                               max_segments=documents.shape[1] if held is None else jnp.shape(held)[1],
                               right_padded=True), finals=finals)
    # Each pair's prompt the one document its halves continue (`Forks.held`).
    forks = None if held is None else Forks(jnp.asarray(held, jnp.int32), depth=1, held=pairs)
    return laid if forks is None else replace(laid, forks=forks)


def _completions(batch, scored: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Each target `[B, W - 1]` (the token at `t + 1`'s at `t`) that counts in its chosen and in its
    rejected half's sum: a completion token its half marks that the scorer scores (`scored`, its weights:
    a token with a predecessor in its half; a half's first token has none)."""
    half = slice_sequence(jnp.asarray(batch[HALVES_KEY], jnp.int32), 1)
    marked = (slice_sequence(jnp.asarray(batch[MASK_KEY]), 1) != 0) & (scored > 0)
    return marked & (half == 1), marked & (half == 2)


def pair_numbers(batch, halved: bool = False) -> tuple[jax.Array, int]:
    """Each token's pair among the batch's windows `[R, W]`, from 1, 0 on padding, and the most pairs a
    batch of its shape holds: each window's own pairs (`PAIRS_KEY`, numbered from 1 in the window, its
    tail's finals by their pair's number) after the windows' before it; where `halved`, each odd window
    the rejected half of the pair the one before it holds the chosen of (`DPOObjective.windows`, a pair's
    halves a window each), the pair its two windows' own whether or not they hold one. Numbered from the
    windows a step reads alone, so rows stacked from several batches or repeated to fill one stay pairs of
    their own."""
    local = whole_along(whole_along(jnp.asarray(batch[PAIRS_KEY], jnp.int32), 1), 0)
    rows, width = local.shape
    count = rows * max(width // 2, 1)
    real = local > 0
    if halved:
        # A pair's two windows its own number, a pair a row as the batch held it.
        return jnp.where(real, (jnp.arange(rows, dtype=jnp.int32) // 2 + 1)[:, None], 0), count
    # The pairs a window opens, and the last number before it.
    opened = jnp.max(local, axis=1)
    return jnp.where(real, (jnp.cumsum(opened) - opened)[:, None] + local, 0), count


def _row_sequence_reduce(anchor: jax.Array, operands: tuple[jax.Array, ...], local_fn, out_tree):
    """Run `local_fn(*operands)` per Explicit row/sequence shard and sum every output leaf across Explicit
    sequence axes without gathering `[R, W]` token arrays (row 18992)."""
    placed = explicit_placement(jax.typeof(anchor))
    if placed is None:
        return local_fn(*operands)
    row_part, seq_part = spec_partitions(placed.spec, 2)
    exp = frozenset(placed.mesh.explicit_axes) - frozenset(placed.mesh.manual_axes)
    row_exp = tuple(a for a in mesh_axes(row_part) if a in exp)
    seq_exp = tuple(a for a in mesh_axes(seq_part) if a in exp)
    axes = frozenset((*row_exp, *seq_exp))
    if not axes:
        return local_fn(*operands)
    row_spec = row_exp[0] if len(row_exp) == 1 else (row_exp or None)
    seq_spec = seq_exp[0] if len(seq_exp) == 1 else (seq_exp or None)
    in_spec = jax.sharding.PartitionSpec(row_spec, seq_spec)
    out_spec = jax.sharding.PartitionSpec(row_spec, None)
    seq_axis = seq_exp[0] if len(seq_exp) == 1 else seq_exp

    def mapped(*args):
        reduced = local_fn(*args)
        return jax.tree.map(lambda leaf: jax.lax.psum(leaf, seq_axis), reduced) if seq_exp else reduced

    out_specs = jax.tree.map(lambda _: out_spec, out_tree)
    with anchor_mesh_scope(anchor)[0]:
        return jax.shard_map(
            mapped, mesh=placed.mesh, axis_names=axes,
            in_specs=(in_spec,) * len(operands), out_specs=out_specs, check_vma=False,
        )(*operands)


def _row_pair_sums(values: jax.Array, chosen: jax.Array, rejected: jax.Array,
                   targets: jax.Array, pairs: int) -> tuple[jax.Array, jax.Array]:
    """Sum per-token `values` into `[R, pairs]` chosen/rejected pair totals row-locally, combining only
    compact `[R_local, pairs]` partials across Explicit sequence shards without gathering `[R, W]`
    across row or sequence axes (row 18992)."""
    values = reductions_dropped(sums_taken(values))
    values, chosen, rejected, targets = placed_alike((values, chosen, rejected, targets))

    def local_rows(v, cm, rm, t):
        def one_row(vr, cr, rr, tr):
            c = jax.ops.segment_sum(jnp.where(cr, vr, 0), jnp.where(cr, tr, 0), num_segments=pairs + 1)[1:]
            r = jax.ops.segment_sum(jnp.where(rr, vr, 0), jnp.where(rr, tr, 0), num_segments=pairs + 1)[1:]
            return c, r

        return jax.vmap(one_row)(v, cm, rm, t)

    return _row_sequence_reduce(values, (values, chosen, rejected, targets), local_rows, (0, 0))


def _row_pair_present(pair_ids: jax.Array, pairs: int) -> jax.Array:
    """Boolean `[R, pairs]` mask of pairs present in each row without gathering `[R, W]` across Explicit
    row or sequence shards (row 18992)."""
    def local_counts(ids):
        return jax.vmap(
            lambda pr: jax.ops.segment_sum((pr > 0).astype(jnp.int32), pr, num_segments=pairs + 1)[1:]
        )(ids)

    return _row_sequence_reduce(pair_ids, (pair_ids,), local_counts, 0) > 0


def _halves(values: jax.Array, batch, scored: jax.Array, halved: bool,
            pairs: int | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Row-local per-pair chosen/rejected sums and weights (`[R, P]` or `[B, 1]` when `halved`), keeping
    rows sharded on Explicit row axes and combining only compact per-pair partials across sequence shards
    (row 18992)."""
    chosen_marks, rejected_marks = _completions(batch, scored)
    pair_ids = jnp.asarray(batch[PAIRS_KEY], jnp.int32)
    if halved:
        values = reductions_dropped(sums_taken(values))
        values, chosen_marks, rejected_marks = placed_alike((values, chosen_marks, rejected_marks))
        chosen_row = reductions_dropped(sums_taken(jnp.sum(jnp.where(chosen_marks, values, 0), axis=1)))
        rejected_row = reductions_dropped(sums_taken(jnp.sum(jnp.where(rejected_marks, values, 0), axis=1)))
        chosen = chosen_row.reshape(-1, 2).sum(axis=1, keepdims=True)
        rejected = rejected_row.reshape(-1, 2).sum(axis=1, keepdims=True)
        row_has_pair = reductions_dropped(sums_taken(jnp.sum((pair_ids > 0).astype(jnp.int32), axis=1))) > 0
        taken = jnp.any(row_has_pair.reshape(-1, 2), axis=1, keepdims=True)
        row_w = Objective.row_weights(batch, pair_ids.shape[0]).astype(values.dtype).reshape(-1, 2)[:, :1]
        taken, row_w = placed_alike((taken, row_w))
        return chosen, rejected, jnp.where(taken, row_w, 0)
    per_row = max(pair_ids.shape[1] // 2, 1) if pairs is None else max(pairs, 1)
    targets = slice_sequence(pair_ids, 1)
    chosen, rejected = _row_pair_sums(values, chosen_marks, rejected_marks, targets, per_row)
    taken = _row_pair_present(pair_ids, per_row)
    row_w = Objective.row_weights(batch, pair_ids.shape[0]).astype(values.dtype)[:, None]
    return chosen, rejected, jnp.where(taken, row_w, 0)


class DPOObjective(TokenScorer):
    """Trains a policy on preference pairs with the DPO loss (arXiv:2305.18290, equation 7).

    The reference is the starting policy, frozen: the objective's average at
    unit decay. `beta` is the KL strength and must be positive. `model`,
    `seq_len` and the scoring `options` are `TokenScorer`'s, with `seq_len`
    one less than a half's longest; a window holds two halves' tokens, several
    pairs packed (`dew.data.preferences.windows`), or with `segments=1`, for a
    model that reads one document a row, a pair a row, its halves each a
    window on an axis of the pair's (`[B, 2, W]`, `PreferencePair`), so whatever
    deals the rows deals whole pairs. The loss reads both as windows `[R, W]`
    (`windows`) and reduces each pair's halves by its number across them
    (`pair_numbers`), one path. The completion mask says which targets
    count. Validation scores the chosen responses' perplexity under the
    policy.

    `balance` trains the routers of a mixture as `ExpertBalance` describes
    (`dew.objectives.routing`), over the completion tokens each pair's forward
    reads: both halves of every pair route, and the counts sum over them.
    """

    ema_is_reference = True
    counts_tokens = False
    _counts_own_flops = True
    """Preference pairs need their windows' geometry, not LM's text rows."""

    keeps_whole_logits = False

    scored_fields = None
    """Validation scores the chosen responses of the pairs alone, for their perplexity, reading the windows'
    layout keys whole (`_evaluation_scores`)."""

    def __init__(self, model, seq_len: int, beta: float = 0.1, *, balance: ExpertBalance | None = None,
                 segments: int | None = None, pairs: int = 1, **options):
        if beta <= 0:
            raise ValueError(f"beta scales the KL term, so it is positive, got {beta}")
        if segments not in (None, 1):
            raise ValueError(f"segments=1 lays a pair a row, its halves a window each; got {segments}")
        if pairs < 1:
            raise ValueError(f"a window holds at least one pair; got pairs={pairs}")
        # A token's place is its own half's, at most `seq_len`, which the model's positions cover.
        super().__init__(model, seq_len, balance=balance, **options)
        self.ema = EMASpec.constant(1.0)
        self.beta = beta
        self.pairs = pairs
        # Packed windows may be shorter. Each half has a target-only final.
        self.context, self.finals = window_shape(self.seq_len + 1, pairs=self.pairs, segments=segments)
        width = self.context + self.finals
        self.inputs = InputSpec(sample=Field.indexing(IDS_KEY, (2, width), self.model) if segments == 1
                                else Field.indexing(IDS_KEY, (width,), self.model, variable_axes=(0,)))
        self.segments = segments

    @property
    def halved(self) -> bool:
        """Whether a batch holds a pair a row, its halves a window each (`segments=1`)."""
        return self.segments == 1

    def _window_shape(self, batch) -> tuple[int, int]:
        shape = jnp.shape(batch[IDS_KEY])
        if len(shape) != (3 if self.halved else 2) or (self.halved and shape[1] != 2) or (
                shape[-1] <= self.finals):
            layout = "batch, 2, W" if self.halved else "batch, W"
            raise ValueError(f"a DPO batch holds windows of packed pairs [{IDS_KEY} shape ({layout}), W past "
                             f"its {self.finals} finals] (dew.data.preferences), got {shape}")
        return shape[0] * (2 if self.halved else 1), shape[-1]

    def loop_input_shape(self, batch) -> tuple[int, int] | None:
        if self.adaptation is not None:
            return None
        return self._input_shape(self._window_shape(batch), self.finals if DOCUMENTS_KEY in batch else 1)

    def windows(self, batch):
        """Pack two halves as consecutive rows and give both their pair's weight."""
        shape = self._window_shape(batch)
        ids = jnp.asarray(batch[IDS_KEY])
        # A pair a row holds its halves' ids and marks alone (`PreferencePair`); its pair, halves and places
        # are its axes'.
        held = ((IDS_KEY, MASK_KEY, REAL_KEY) if self.halved else
                (IDS_KEY, MASK_KEY, REAL_KEY, PAIRS_KEY, HALVES_KEY, POSITIONS_KEY,
                 *((DOCUMENTS_KEY,) if DOCUMENTS_KEY in batch else ())))
        for key in held:
            if jnp.shape(batch[key]) != ids.shape:
                raise ValueError(f"{key} has shape {tuple(jnp.shape(batch[key]))} for {tuple(ids.shape)} "
                                 f"{IDS_KEY}; a window's fields hold one entry a token")
        if not self.halved:
            return batch
        rows = ids.shape[0]
        real = jnp.asarray(batch[REAL_KEY]) > 0
        real, halves = placed_alike((real, jnp.arange(1, 3, dtype=jnp.int32)[None, :, None]), broadcast=True)
        real, positions = placed_alike((real, jnp.arange(ids.shape[-1], dtype=jnp.int32)), broadcast=True)
        axes = {PAIRS_KEY: real.astype(jnp.int32),
                HALVES_KEY: jnp.where(real, halves, 0),
                POSITIONS_KEY: jnp.where(real, positions, 0)}
        laid = {key: jnp.reshape(value, shape)
                for key, value in {**{key: jnp.asarray(batch[key]) for key in held}, **axes}.items()}
        if VALID_ROWS in batch:
            laid[VALID_ROWS] = jnp.repeat(jnp.asarray(batch[VALID_ROWS]).reshape(rows), 2)
        return {**batch, **laid}

    def _window_host_geometry(self, batch: Batch):
        ids = np.asarray(batch[IDS_KEY], np.int32)
        real = np.asarray(batch[REAL_KEY]) > 0
        if self.halved:
            rows = ids.shape[0] * 2
            ids, real = ids.reshape(rows, ids.shape[-1]), real.reshape(rows, real.shape[-1])
        finals = self.finals if DOCUMENTS_KEY in batch else 1
        documents = np.asarray(batch[DOCUMENTS_KEY], np.int32) if DOCUMENTS_KEY in batch else None
        if self.halved and documents is not None:
            documents = documents.reshape(ids.shape)
        parents = None
        predecessors = None
        if documents is not None and (PARENTS_KEY in batch or finals > 1):
            forks = None
            if PARENTS_KEY in batch:
                parents = np.asarray(batch[PARENTS_KEY], np.int32)
                if self.halved:
                    parents = parents.reshape(ids.shape[0], parents.shape[-1])
                forks = Forks(parents, depth=1, held=self.pairs)
            max_segments = max(1, int(documents.max())) if documents.size else 1
            predecessors = window_predecessors(documents, finals, forks, max_segments, xp=np)
        return ids, real, documents, finals, parents, predecessors

    def _document_geometry(self, batch: Batch) -> tuple[np.ndarray, np.ndarray]:
        """Real input tokens per preference document and each document's visible ancestor-chain length."""
        _, real, documents, finals, parents, _ = self._window_host_geometry(batch)
        return document_fork_lengths(
            real[:, :-finals], None if documents is None else documents[:, :-finals], parents)

    def _head_lengths(self, batch: Batch) -> np.ndarray:
        """Valid target-to-predecessor edges per window projected by the full LM head before completion
        masking (row 19121): differs from trunk input tokens when shared prefixes or multi-final windows
        gather predecessor states."""
        ids, real, documents, _, _, predecessors = self._window_host_geometry(batch)
        scored = scored_targets(np, ids, self.pad_id, real, documents, 0, predecessors=predecessors)
        return np.sum(scored > 0, axis=-1, dtype=np.int64)

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """Real input tokens per preference document before the finals tail (row 17758)."""
        return self._document_geometry(batch)[0]

    def _prediction_lengths(self, batch: Batch, depth: int = 0) -> np.ndarray:
        """Scored completion targets per preference row (row 17758)."""
        del depth
        ids, real, documents, _, _, predecessors = self._window_host_geometry(batch)
        scored = scored_targets(np, ids, self.pad_id, real, documents, 0, predecessors=predecessors)
        mask = np.asarray(batch[MASK_KEY])
        if self.halved:
            mask = mask.reshape(ids.shape)
        per_window = np.sum((mask[:, 1:] != 0) & (scored > 0), axis=-1, dtype=np.int64)
        return per_window.reshape(-1, 2).sum(axis=-1) if self.halved else per_window

    def model_flops(self, model, batch: Batch) -> float:
        """Forward FLOPs of policy plus frozen reference over preference windows (rows 17758, 19121):
        trunk counts real input documents with fork visibility, while the full head counts all valid
        gathered target-to-predecessor edges before `_halves` masking."""
        model = self._counted_trunk(model)
        lengths, ancestors = self._document_geometry(batch)
        head_lengths = self._head_lengths(batch)
        single = forked_flops(model, lengths, ancestors, training=False) + self._head_forward_flops(
            model, head_lengths)
        return 2.0 * single

    def training_flops(self, model, batch: Batch) -> float:
        """Training FLOPs of policy plus 1x forward of frozen reference over windows (rows 17758, 19121)."""
        model = self._counted_trunk(model)
        lengths, ancestors = self._document_geometry(batch)
        head_lengths = self._head_lengths(batch)
        policy = forked_flops(model, lengths, ancestors, training=True) + self._head_training_flops(
            model, head_lengths)
        reference = forked_flops(model, lengths, ancestors, training=False) + self._head_forward_flops(
            model, head_lengths)
        return policy + reference

    def loss(self, variables, batch, step):
        """Compute the preference term over each pair's completion tokens.

        It also reports `rewards/chosen`, `rewards/rejected` and `accuracy`,
        the fraction of pairs whose chosen reward is higher.
        """
        statistics, aux, _ = self._preference(variables, batch, step)
        return statistics, aux

    def _preference(self, variables, batch, step, *, predict: bool | None = None):
        """The preference loss and its reports, with the policy's scores of the windows behind them
        (`token_scores`' `predict`)."""
        if step.ema is None:
            raise ValueError(
                "the DPO reference reads step.ema, but the objective keeps no EMA; "
                "a DPO run always freezes one")
        # The pass count its microbatch drew, which the policy and its reference run alike.
        passes = loop_passes_given(batch)
        batch = self.windows(batch)
        ids = jnp.asarray(batch[IDS_KEY])
        laid = window_coordinates(batch, self.finals, self.pairs)
        # The policy and its reference score the windows in one forward each, through the same function,
        # so a policy equal to its reference earns zero rewards wherever the two compile alike.
        real = slice_sequence(jnp.asarray(batch[REAL_KEY]), None, -self.finals) > 0
        with watched_positions(real if step.watched is not None else None):
            policy = self.token_scores(variables, ids, coordinates=laid, qk_stats=step.qk_stats,
                                       predict=predict, progress=self.progress(step),
                                       routing=self.balance is not None, watched=step.watched is not None,
                                       loop_passes=passes, amax=step.amax)
        reference = self.token_scores(step.ema, ids, coordinates=laid, progress=self.progress(step),
                                      loop_passes=passes)
        policy_chosen, policy_rejected, weights = _halves(
            -policy.losses, batch, policy.weights, self.halved, self.pairs)
        ref_chosen, ref_rejected, _ = _halves(
            -reference.losses, batch, policy.weights, self.halved, self.pairs)
        ones = jnp.ones((*weights.shape, 1), dtype=weights.dtype)
        terms, (pair_chosen, pair_rejected) = preference_logsigmoid_terms(
            policy_chosen[..., None], policy_rejected[..., None],
            ref_chosen[..., None], ref_rejected[..., None], ones, ones, self.beta)
        # Each row's pairs remain sharded on axis 0; `row_mean` and `accuracy` reduce additive stats.
        counted = weights.astype(terms.dtype)
        accuracy = self.accuracy((pair_chosen > pair_rejected).astype(jnp.float32), {}, counted)
        statistics = self.row_mean(terms, {}, weights=counted)
        reported: dict[str, jax.Array | Pooled] = {
            "rewards/chosen": self.row_mean(pair_chosen, {}, weights=counted),
            "rewards/rejected": self.row_mean(pair_rejected, {}, weights=counted),
            "accuracy": accuracy,
        }
        effects = None
        if self.balance is not None:
            statistics, effects, metrics = self.balance.compose(
                variables, statistics, policy.routing or {}, batch, self._routed_queries(batch),
                {} if laid is None else {COORDINATES_FIELD: laid})
            reported.update(metrics)
        return statistics, Aux[Variables](reported, qk_stats=policy.qk, effects=effects,
                                          inspected=policy.inspected, amax=policy.amax), policy

    def _routed_queries(self, batch) -> jax.Array:
        """The router positions that count, `[B, W - finals]`: each half's completion tokens among the
        inputs, none in a repeat window (`VALID_ROWS`)."""
        mask = jnp.asarray(batch[MASK_KEY])
        rows = self.row_weights(batch, mask.shape[0]) > 0
        return (slice_sequence(mask, None, -self.finals) != 0) & rows[:, None]

    def _evaluation_scores(self, params, batch, step) -> TokenScores:
        """The chosen responses' per-token cross entropies, with their completion marks as weights."""
        laid = self.windows(batch)
        scores = self.token_scores(params, jnp.asarray(laid[IDS_KEY]), predict=True,
                                   coordinates=window_coordinates(laid, self.finals, self.pairs))
        assert scores.correct is not None
        return self._chosen(scores.losses, scores.correct, scores.weights, batch)

    def _validation_scores(self, params, batch, step):
        """The preference loss and the chosen responses' scores, from the
        policy's one scoring of the windows."""
        statistics, _, policy = self._preference(params, batch, step, predict=True)
        assert policy.correct is not None
        return statistics, self._chosen(policy.losses, policy.correct, policy.weights, batch)

    def _chosen(self, losses, correct, scored, batch) -> TokenScores:
        """The chosen halves' scores over the windows (`windows`), with their completion marks the scorer
        scores as weights, a row of `batch`'s: a pair's two windows end to end where `halved`."""
        chosen, _ = _completions(self.windows(batch), scored)
        scores = TokenScores(losses=losses, weights=chosen.astype(losses.dtype), correct=correct)
        if not self.halved:
            return scores
        rows = jnp.shape(batch[IDS_KEY])[0]
        return jax.tree.map(lambda leaf: jnp.reshape(leaf, (rows, -1)), scores)
