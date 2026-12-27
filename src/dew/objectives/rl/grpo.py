"""Group-relative policy optimization over sampled rollouts.

A `GRPOObjective` scores tokens as `LMObjective` does (`TokenScorer`), and its
loss is the section 6 composition from `dew.rl`: a clipped policy surrogate plus `beta` times the
k3 KL against the frozen reference. It reads the one batch layout
`sessions.pack` builds, which every rollout in Dew produces: rows of strictly
merged chains with `text_segment_ids` and `text_positions`, every column
`[rows, width]` and aligned with `input_ids`. `behavior_log_probs` stands in
for `old_log_probs` when no proximal rescoring supplied one.

The reference is the objective's own frozen tree, `step.ema` at unit decay,
rescored only when `beta` is positive. Validation scores the prompts' own
perplexity, since a validation pass never samples.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct

from dew.artifacts import TokenScores
from dew.batch import SEGMENTS_FIELD, Batch, Variables, loop_passes_given, thaw
from dew.data.prompts import LENGTH_KEY, PROMPT_KEY
from dew.inputs import Field, InputSpec
from dew.layout import head_projected_lengths, real_slots
from dew.nn.flops import MissingFlopsCount, document_fork_lengths, forked_flops
from dew.nn.inputs import rotate_rows
from dew.nn.precision import at_least_fp32, fp32_sum, weighted_total
from dew.nn.progress import END, Progress
from dew.nn.protocols import (
    CountedLogits,
    LogitsWidth,
    Looped,
    Looping,
    StatesVocabulary,
    head_table,
    logits_width,
)
from dew.nn.scatter import slice_sequence, token_placed
from dew.nn.sharding import whole_along
from dew.objectives.base import Aux, EMASpec, Pooled, Ratio, Shown, Source
from dew.objectives.lm.chunked import (
    centered_score_loss,
    final_read,
    logits_centered_score_loss,
    logits_oprd_surrogate_loss,
    model_logits,
    oprd_surrogate_loss,
)
from dew.objectives.routing import ExpertBalance
from dew.rl import behavior_importance_weights, k3_kl, masked_mean, sequence_log_ratio, token_log_ratio
from dew.rl.surrogate import (
    behavior_band_weights,
    cispo_terms,
    clipped_surrogate_terms,
    effective_size,
    gmpo_terms,
    mismatch_metrics,
    reinforce_terms,
    sequence_rejection_mask,
    sequence_sum,
    weight_sums,
)

from ..lm.objective import Scores, TokenScorer, _unpadded
from .sessions import (
    ADVANTAGES_KEY,
    BEHAVIOR_LOG_PROBS_KEY,
    DISTILLED_SUPPORT_KEY,
    FORK_PARENTS_KEY,
    HEAD_IDS_KEY,
    HEAD_LOG_PROBS_KEY,
    IDS_KEY,
    OLD_LOG_PROBS_KEY,
    POSITIONS_KEY,
    RESPONSE_MASK_KEY,
    ROUTED_KEY,
    SEGMENT_IDS_KEY,
    SESSION_WEIGHTS_KEY,
    SUPPORT_COLUMNS_KEY,
    SUPPORT_KEY,
    TEACHER_LOG_PROBS_KEY,
    centered_heads,
    centered_heads_schema,
    centered_heads_valid,
    invalid_support,
    packed_coordinates,
    routing_of,
)

# ppo, gspo and cispo were checked against verl at 12ebe0c; every method against its paper's form
# (tests/test_rl_methods.py).
POLICY_LOSSES = ("ppo", "gspo", "cispo", "gmpo", "reinforce")
AGGREGATIONS = ("token-mean", "session-mean", "constant")
"""How the per-token terms reduce: over every kept token, over each session's then the sessions', or
each session's sum over a constant number of tokens (`aggregation_tokens`, Dr. GRPO's generation
budget, one for RLOO's sequence sums) averaged over the sessions."""
KL_TERMS = ("k3", "k2")
"""The reference penalty's estimator: k3 (GRPO's), or k2, half the squared log-ratio (REINFORCE++'s loss,
arXiv:2501.03262 equation 8 and appendix B.1)."""


class _Terms(NamedTuple):
    """The loss's inputs on the packed grid, aligned with `input_ids`: current,
    old and behavior log-probabilities, advantages, the trainable mask, chain
    ids, the per-session weights when the batch carries them, and whether the
    old policy was rescored rather than standing in for behavior. The policy's
    live QK collection and routers' choices come with them where the step asks,
    and the states its head scored where a reverse distillation reads them."""

    policy: jax.Array
    old: jax.Array
    behavior: jax.Array
    advantages: jax.Array
    mask: jax.Array
    segments: jax.Array
    session_weights: jax.Array | None
    proximal: bool
    qk_stats: Variables | None
    routing: Variables | None
    inspected: Variables | None = None
    amax: Variables | None = None
    hidden: jax.Array | None = None


def onto_ids(batch, scores: jax.Array) -> jax.Array:
    """Move `[rows, width - 1]` scores of each prefix onto the id it predicts, as `[rows, width]`.

    Entry t then scores `input_ids[t]` from its chain's prefix, and it is zero
    where `response_mask` is, every chain start and all padding included.
    """
    wide = at_least_fp32(scores.dtype)
    mask = jnp.asarray(batch[RESPONSE_MASK_KEY])
    scores_whole = whole_along(scores, 1)
    shifted = jnp.concatenate([jnp.zeros_like(slice_sequence(scores_whole, None, 1), wide),
                               scores_whole.astype(wide)], axis=1)
    return jnp.where(mask != 0, token_placed(shifted, mask), 0.0)


@struct.dataclass
class EffectiveSize(Pooled):
    """The importance weights' effective sample size (`dew.rl.surrogate.effective_size`) kept as the sums it
    reads (`weight_sums`), which a step read in microbatches adds up before reading it: the whole batch's,
    no microbatch's alone."""

    total: jax.Array
    squares: jax.Array
    count: jax.Array

    def mean(self) -> tuple[jax.Array, jax.Array]:
        return effective_size(self.total, self.squares, self.count), self.count > 0


def _over_tokens(means: Mapping[str, jax.Array], mask: jax.Array) -> dict[str, Ratio]:
    """`means`, each over the tokens `mask` keeps, as the ratios they are of a total to a count of tokens, so
    a step read in microbatches logs its whole batch's mean, each microbatch weighed by its own tokens."""
    count = jax.lax.stop_gradient(jnp.sum(mask))
    return {name: Ratio(mean * count, count) for name, mean in means.items()}


def _band(name: str, band) -> tuple[float, float] | None:
    if band is None:
        return None
    low, high = (float(value) for value in band)
    if not 0 < low <= high:
        raise ValueError(f"{name} is a (low, high) ratio band with 0 < low <= high, got {band}")
    return low, high


def _teacher(model: nn.Module, passes: int | None) -> nn.Module:
    """The bound starting policy at its fixed teacher depth, even in later, shorter training phases."""
    if passes is None:
        return model
    loop = model.loop if isinstance(model, Looped) else None
    if type(passes) is not int or passes < 1 or loop is None or passes > loop.steps:
        raise ValueError(f"oprd_teacher_passes is a positive count of passes within the loop's "
                         f"{None if loop is None else loop.steps}, or None, got {passes!r}")
    if passes == loop.steps:
        return model
    if not isinstance(model, Looping):
        raise ValueError("a different teacher depth requires a model that can change its loop")
    horizon = loop.backprop_steps
    teacher = model.with_passes(passes, backprop_steps=None if horizon is None else min(horizon, passes))
    if not isinstance(teacher, nn.Module):
        raise ValueError("the model cannot run the requested teacher depth")
    return teacher


class GRPOObjective(TokenScorer):
    """Trains a policy on sampled rollouts with the GRPO loss (arXiv:2402.03300, equation 4).

    By default the loss is verl's: the dual-clipped surrogate, averaged over
    the tokens of the response mask, plus `beta` times the token-mean k3 KL
    to the frozen reference (`verl/trainer/ppo/core_algos.py`,
    `compute_policy_loss_vanilla` with `token-mean` and `kl_penalty_forward`
    with `k3`).

    `beta` sets the KL strength. A frozen reference is kept for a KL term,
    a reference reward or a teacher scored by the scheduler.
    `kl_term` is its estimator (`KL_TERMS`). `reward_kl` is a reference
    penalty in the reward instead (RLOO's, arXiv:2402.14740 equation 3): the
    rollout subtracts `reward_kl` times each call's summed log-ratio of the
    proximal policy to the reference from that call's reward before its
    estimator compares returns (`RolloutScheduler`), and the loss adds no term.
    `epsilon_low`, `epsilon_high` and `dual_clip` are the clip points.
    `model`, `seq_len` and the scoring `options` are `TokenScorer`'s, with
    `seq_len` one less than the row width; the response mask says which
    targets count. A positive `beta` reads the starting policy, frozen at unit
    decay, as the reference.

    `balance` trains the routers of a mixture as `ExpertBalance` describes
    (`dew.objectives.routing`), over the response tokens the policy's forward
    reads; each chain of a packed row is a document of its own.

    `policy_loss` picks the surrogate:

    - `"ppo"`, verl's `compute_policy_loss_vanilla`.
    - `"gspo"`, verl's `compute_policy_loss_gspo`. It clips the sequence ratio
      from `sequence_log_ratio` and has no dual clip. A sequence here is a
      packed chain.
    - `"cispo"`, verl's `compute_policy_loss_cispo`.

    `aggregation` is `"token-mean"` (verl's default) or `"session-mean"`.
    Session-mean takes each session's token mean and averages those over
    sessions, so a long session, or one split over several rows, counts as
    one. That is Agent Lightning's `per_rollout_mean`, and verl's
    `seq-mean-token-mean` when a session is one row. The batch holds the
    weights in `session_weights`.

    Behavior corrections compare `behavior_log_probs` with the proximal
    policy (`old_log_probs`), all detached, as verl's `rollout_corr_helper`
    does. `behavior_importance` is a single threshold, like verl's
    `rollout_is_threshold`: a number caps the token ratio (TIS), and a
    `(low, high)` pair zeroes the ratio outside the band (IcePop).
    `sequence_mask` and `geometric_mask` reject every token of a sequence
    whose summed (`seq_sum_k1`) or mean (`seq_mean_k1`) k1 statistic lies
    outside `(log low, log high)`. Whenever behavior likelihoods are present,
    the metrics include `mismatch/kl`, `mismatch/k3_kl` and `mismatch/ess`,
    and the fraction of trainable tokens each correction masked.

    Without `old_log_probs`, the corrections follow verl's bypass mode. They
    compare the detached current policy with behavior, and the band only
    masks. A TIS cap is refused in that mode, because the ratio is already
    current over behavior.

    When a packed batch holds engine records, the loss replays them.
    `routed_experts`/`routed` make every router use the experts the engine
    used (R3), each routed site its own where the records are keyed by site
    (`sessions.routing_of`). `support_ids`/`support_columns` renormalize each sampled id
    over the ids its top-k/top-p sampler kept, at `sampling_temperature`
    (applied after any final softcap), so the policy likelihood is compared
    with a filtered behavior likelihood (DeepSeek-V3.2 section 3.1). Set
    `sampling_temperature` to the engine's when the engine reports processed
    likelihoods; raw ones need 1.0.

    `score_centering` subtracts from each trained token's ascent the score's expectation under its sampler
    (Marek and Ryabinin, "Score Centering Stabilizes Off-policy Reinforcement Learning", eq. 8;
    `chunked.centered_score_loss`): the sampler's head (`head_ids`, `head_log_probs`, which rollouts
    record under `Sampling(head=K)`) and its tail, modeled by the policy's rescaled to the sampler's tail
    mass, so a sampler that drifts from the trained policy moves it by no constant. It weighs each token as
    the policy term's derivative does, so it composes with every `policy_loss`, aggregation, mask and
    importance correction, at `sampling_temperature`.

    `oprd_lambda` adds on-policy reverse distillation's projected surrogate at that weight
    (`chunked.oprd_surrogate_loss`): within each trained token's student top-K support
    (`oprd_ids`), the policy term's own ascent in the logits moves further along the unit
    reverse-KL descent toward the teacher (`oprd_teacher_log_probs`) wherever the two agree,
    and not at all where they do not. Its sum over the tokens is reduced as the policy term's
    is, over the same mass, at `sampling_temperature`. `oprd_decay_steps` takes the weight
    linearly to zero over that many committed updates, so the run ends on the policy term
    alone; None holds it. With `oprd_top_k`, a rollout scheduler scores both columns itself
    beside its proximal rescoring while the weight is above zero (`proximal_and_oprd`,
    `scheduler.scored_rows_with_oprd`): the student's top `oprd_top_k` ids and, over them, the
    frozen starting policy (the state's reference, which the objective then keeps) as the
    teacher, `oprd_chunk_tokens` tokens of a row a block, a looped teacher at
    `oprd_teacher_passes` where set (within its loop's steps). After decay the scheduler
    skips the teacher and emits both columns at width zero.
    """

    # The loss is a policy-gradient surrogate: its value is no measure of
    # progress, so it is shown without a direction.
    shown: Mapping[str, Shown] = {"loss": Shown()}

    ema_is_reference = True

    counts_tokens = False
    """Rollout/packing geometry is supplied by its own objective count, not inherited LM rows."""

    _counts_own_flops = True

    keeps_whole_logits = False

    scored_fields = (PROMPT_KEY, LENGTH_KEY)
    """Validation scores the prompts alone, for their perplexity under the policy."""

    def __init__(self, model: nn.Module | Source[nn.Module], seq_len: int, beta: float = 0.0,
                 epsilon_low: float = 0.2, epsilon_high: float = 0.2,
                 dual_clip: float = 3.0, *, policy_loss: str = "ppo", aggregation: str = "token-mean",
                 behavior_importance: float | tuple[float, float] | None = None,
                 sequence_mask: tuple[float, float] | None = None,
                 geometric_mask: tuple[float, float] | None = None,
                 sampling_temperature: float = 1.0, balance: ExpertBalance | None = None,
                 aggregation_tokens: int | None = None, kl_term: str = "k3", reward_kl: float = 0.0,
                 oprd_lambda: float = 0.0, oprd_decay_steps: int | None = None, oprd_top_k: int = 0,
                 oprd_chunk_tokens: int = 128, oprd_teacher_passes: int | None = None,
                 score_centering: bool = False, **options):
        if beta < 0 or reward_kl < 0:
            raise ValueError(f"beta and reward_kl scale a KL penalty, so they are non-negative, got {beta} "
                             f"and {reward_kl}")
        if not oprd_lambda >= 0:
            raise ValueError(f"oprd_lambda weighs a distillation term, so it is non-negative, got "
                             f"{oprd_lambda}")
        if oprd_decay_steps is not None and (type(oprd_decay_steps) is not int or oprd_decay_steps < 1):
            raise ValueError(f"oprd_decay_steps is a positive number of updates or None, got "
                             f"{oprd_decay_steps}")
        if type(oprd_top_k) is not int or oprd_top_k < 0:
            raise ValueError(f"oprd_top_k is a count of the student's top ids, zero for none, got "
                             f"{oprd_top_k!r}")
        if type(oprd_chunk_tokens) is not int or oprd_chunk_tokens < 1:
            raise ValueError(f"oprd_chunk_tokens is a positive count of tokens, got {oprd_chunk_tokens!r}")
        if policy_loss not in POLICY_LOSSES:
            raise ValueError(f"policy_loss must be one of {POLICY_LOSSES}, got {policy_loss!r}")
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {aggregation!r}")
        if (aggregation == "constant") != (aggregation_tokens is not None):
            raise ValueError("aggregation_tokens is the constant a session's sum is divided by, which the "
                             "constant aggregation alone reads and needs")
        if aggregation_tokens is not None and (type(aggregation_tokens) is not int or aggregation_tokens < 1):
            raise ValueError("aggregation_tokens is a positive number of tokens")
        if kl_term not in KL_TERMS:
            raise ValueError(f"kl_term must be one of {KL_TERMS}, got {kl_term!r}")
        self.aggregation_tokens = aggregation_tokens
        self.kl_term = kl_term
        self.reward_kl = reward_kl
        self.oprd_lambda = float(oprd_lambda)
        self.oprd_decay_steps = oprd_decay_steps
        self.oprd_top_k, self.oprd_chunk_tokens = oprd_top_k, oprd_chunk_tokens
        self.oprd_teacher_passes = oprd_teacher_passes
        self.score_centering = score_centering
        super().__init__(model, seq_len, balance=balance, **options)
        self._teacher_model = _teacher(self.model, oprd_teacher_passes)
        # The reference is the starting policy, frozen at unit decay, where a KL term reads it, or the
        # reverse distillation scores it as its teacher (`distills_at`).
        distills = self.oprd_lambda > 0 and self.oprd_top_k > 0
        self.ema = EMASpec.constant(1.0 if beta > 0 or reward_kl > 0 or distills else None)
        # The batch is packed `input_ids` rows, not the LM's text windows, its ids the model's embedding
        # table's, checked before scoring as an LM run's are (`Field.indexing`, row 9018; PPO's actor too).
        self.inputs = InputSpec(sample=Field.indexing(IDS_KEY, (seq_len + 1,), self.model))
        self.beta = beta
        self.epsilon_low = epsilon_low
        self.epsilon_high = epsilon_high
        self.dual_clip = dual_clip
        if isinstance(behavior_importance, tuple):
            behavior_importance = _band("behavior_importance", behavior_importance)
        elif behavior_importance is not None:
            if isinstance(behavior_importance, bool) or not behavior_importance > 0:
                raise ValueError("behavior_importance is a positive TIS cap, a (low, high) IcePop band, "
                                 "or None to disable correction")
            behavior_importance = float(behavior_importance)
        self.behavior_importance: float | tuple[float, float] | None = behavior_importance
        """The off-policy correction, normalised: a TIS cap (a float), an IcePop band (low, high),
        or None; the scheduler and the loss read this one value."""
        self.sequence_mask = _band("sequence_mask", sequence_mask)
        self.geometric_mask = _band("geometric_mask", geometric_mask)
        self.policy_loss = policy_loss
        self.aggregation = aggregation
        if not sampling_temperature > 0:
            raise ValueError(f"sampling_temperature is a positive temperature, got {sampling_temperature}")
        self.sampling_temperature = sampling_temperature

    def rollout_actor(self) -> tuple[GRPOObjective, str | None]:
        """Return `(actor, subtree)` for `RolloutScheduler` policy scoring and reference penalties."""
        return self, None

    def reference_penalty(self, policy: jax.Array, reference: jax.Array, weights: jax.Array,
                          mass: jax.Array) -> Ratio:
        """The loss's reference penalty over the current likelihoods `policy` and the reference's, by
        `kl_term` (k3, or k2: half the squared log-ratio), reduced as the policy term is: `weights` and
        `mass` are `policy_ratio`'s, so it is a token, session or constant mean as the method's is."""
        delta = policy - jax.lax.stop_gradient(reference)
        # Halved before it is squared out: k2 is representable wherever its log-ratio's square halved is.
        terms = k3_kl(policy, reference) if self.kl_term == "k3" else delta * (0.5 * delta)
        return Ratio(weighted_total(terms, weights)[0], mass)

    # A packed rollout batch's geometry, which the host counts its tokens by (`real_lengths`,
    # `scored_tokens`): it holds no text field (a PPO actor's count read one, row 17565).
    def _token_geometry(self, batch) -> tuple[np.ndarray, dict]:
        """Its ids (`IDS_KEY`) and each slot's chain (`SEGMENT_IDS_KEY`, 0 a padding slot's), on the host."""
        return np.asarray(batch[IDS_KEY]), {SEGMENTS_FIELD: np.asarray(batch[SEGMENT_IDS_KEY])}

    def _document_geometry(self, batch: Batch) -> tuple[np.ndarray, np.ndarray]:
        """Real input tokens per packed document and each document's visible ancestor-chain length."""
        tokens, fields = self._token_geometry(batch)
        valid, documents = self._counted_tokens(tokens, fields)
        parents = np.asarray(batch[FORK_PARENTS_KEY], np.int32) if FORK_PARENTS_KEY in batch else None
        return document_fork_lengths(
            valid[:, :-1], None if documents is None else documents[:, :-1], parents)

    def _head_lengths(self, batch: Batch) -> np.ndarray:
        """Real hidden-state rows per rollout row projected by the full LM head (row 19212): keeps real
        packed document-end states when no predecessor gather runs, and counts real gathered predecessor
        states when `FORK_PARENTS_KEY` gathers targets, separate from trunk/critic lengths and edges."""
        tokens, fields = self._token_geometry(batch)
        valid, documents = self._counted_tokens(tokens, fields)
        parents = np.asarray(batch[FORK_PARENTS_KEY], np.int32) if FORK_PARENTS_KEY in batch else None
        return head_projected_lengths(tokens, self.pad_id, valid, documents, 1, parents)

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """Real input tokens per packed rollout document before the trailing shift."""
        return self._document_geometry(batch)[0]

    def _prediction_lengths(self, batch, depth: int = 0) -> np.ndarray:
        """Each row's targets the loss scores: its sampled ids (`RESPONSE_MASK_KEY`), no prompt's; it
        scores no prediction depth (`mtp_weight`), whose rows a count reads apart (`_prediction_rows`)."""
        del depth
        return np.sum(np.asarray(batch[RESPONSE_MASK_KEY]) != 0, axis=-1, dtype=np.int64)

    def _policy_head_flops(self, model: CountedLogits, batch: Batch, head_rows: np.ndarray, *,
                           training: bool, include_terms: bool) -> float:
        """Head work of a GRPO forward: one live full-head pass over `head_rows` (all real next-token
        input states including prompt states; non-unit `sampling_temperature` replaces the untempered
        losses before any read), ragged `support_log_probs`, plus optional `score_centering` (K+1) and
        `oprd_lambda` (K) terms."""
        head = (self._head_training_flops(model, head_rows)
                if training else self._head_forward_flops(model, head_rows))
        if SUPPORT_KEY in batch:
            columns = np.asarray(batch[SUPPORT_COLUMNS_KEY], np.int32)
            entries = np.sum(columns > 0, axis=-1, dtype=np.int64)
            # `sampled_log_probs` runs full `model_logits` whenever `support` is present and no
            # `OutputTable` matrix serves the head, even on a support-empty microbatch.
            if self._head_uses_full_logits(model) or entries.any():
                head += self._selected_head_flops(model, head_rows, entries, training=training)
        if not include_terms:
            return head
        ids = np.asarray(batch[IDS_KEY], np.int32)[:, 1:]
        moving = (np.asarray(batch[RESPONSE_MASK_KEY])[:, 1:] != 0) & (ids >= 0)
        if self.score_centering:
            if HEAD_IDS_KEY not in batch:
                raise MissingFlopsCount("score_centering FLOP accounting requires head_ids in the batch")
            head_ids = np.asarray(batch[HEAD_IDS_KEY], np.int32)[:, 1:]
            cols = (np.sum((head_ids >= 0) & moving[..., None], axis=(-2, -1), dtype=np.int64)
                    + np.sum(moving, axis=-1, dtype=np.int64))
            if cols.any():
                head += self._selected_head_flops(model, head_rows, cols, training=training)
        if self.oprd_lambda > 0 and self._distilled(batch):
            if DISTILLED_SUPPORT_KEY not in batch:
                raise MissingFlopsCount("OPRD FLOP accounting requires distilled_support in the batch")
            dist_ids = np.asarray(batch[DISTILLED_SUPPORT_KEY], np.int32)[:, 1:]
            cols = np.sum((dist_ids >= 0) & moving[..., None], axis=(-2, -1), dtype=np.int64)
            if cols.any():
                head += self._selected_head_flops(model, head_rows, cols, training=training)
        return head

    def model_flops(self, model, batch: Batch) -> float:
        """Forward FLOPs of policy trunk/heads plus optional frozen `beta > 0` reference (rows 17758,
        19212)."""
        return self._policy_flops(model, batch, training=False)

    def training_flops(self, model, batch: Batch) -> float:
        """Training FLOPs of policy trunk/heads plus 1x forward of frozen `beta > 0` reference (rows 17758,
        19212)."""
        return self._policy_flops(model, batch, training=True)

    def _policy_flops(self, model, batch: Batch, *, training: bool) -> float:
        """The policy's trunk and heads, a training step's or a forward's (`training`), and the frozen
        reference's forward where `beta > 0` scores against it."""
        model = self._counted_trunk(model)
        lengths, ancestors = self._document_geometry(batch)
        head_rows = self._head_lengths(batch)
        policy = forked_flops(model, lengths, ancestors, training=training) + self._policy_head_flops(
            model, batch, head_rows, training=training, include_terms=True)
        reference = (forked_flops(model, lengths, ancestors, training=False) + self._policy_head_flops(
            model, batch, head_rows, training=False, include_terms=False) if self.beta > 0 else 0.0)
        return policy + reference

    def packed_log_probs(self, params: Variables, batch, *, progress: Progress = END) -> jax.Array:
        """Return each packed id's log-probability given its own chain's prefix, placed by `onto_ids`, the
        policy at the run's `progress` where it reads it (`dew.nn.progress`), its end by default.

        The loss and a proximal rescoring share its scoring path. A
        packed column whose shape differs from `input_ids` raises `ValueError`.
        Where its step asks for the attention logit maxima (`Step.qk_stats`), or the
        routers' choices for a balance (`balance`), the loss scores through
        `_packed_scores`, which returns them from the same forward, so an override
        of this method must override that one too.
        """
        return self._packed_scores(params, batch, progress=progress)[0]

    def _packed_scores(self, params: Variables, batch, *, qk_stats: bool = False, routing: bool = False,
                       watched: bool = False, progress: Progress = END, amax: bool = False
                       ) -> tuple[jax.Array, Scores]:
        """The packed policy likelihoods and their live `Scores`: the QK collection where `qk_stats` asks
        for it, the routers' choices where `routing` does, the watched activations where the step
        watches (`watched`), and the delayed-scaling NVFP4 projections' largest where `amax` asks."""
        ids = jnp.asarray(batch[IDS_KEY], jnp.int32)
        for key in (SEGMENT_IDS_KEY, POSITIONS_KEY, RESPONSE_MASK_KEY):
            if jnp.shape(batch[key]) != ids.shape:
                raise ValueError(f"{key} has shape {jnp.shape(batch[key])}; a packed column has "
                                 f"the shape of {IDS_KEY}, {ids.shape}")
        routed = routing_of(batch)
        routes = None if routed is None else (routed, batch.get(ROUTED_KEY))
        # The rollout's packed columns laid out once (`Coordinates`), the layout the model reads, its
        # groups' shared prompts among them (`packed_coordinates`).
        laid = packed_coordinates(batch)
        scores = self.token_scores(params, ids, coordinates=laid, routes=routes, qk_stats=qk_stats,
                                   routing=routing, watched=watched, progress=progress,
                                   loop_passes=loop_passes_given(batch), amax=amax)
        support = (None if SUPPORT_KEY not in batch
                   else (batch[SUPPORT_KEY], batch[SUPPORT_COLUMNS_KEY]))
        sampled = self.sampled_log_probs(params, scores, ids, support, self.sampling_temperature)
        return onto_ids(batch, sampled), scores

    def _terms(self, params, batch, *, qk_stats: bool = False, watched: bool = False,
               progress: Progress = END, amax: bool = False) -> _Terms:
        """Read a packed batch onto its own `[rows, width]` grid.

        The old policy is `old_log_probs` when a rescoring or the sampler
        supplied it, and the recorded behavior otherwise. The rollout's columns
        are read at the policy's precision, at least fp32, so a float64 twin's
        terms are its own float64 and a run's its float32.
        """
        shape = jnp.shape(batch[RESPONSE_MASK_KEY])
        for key in (ADVANTAGES_KEY, BEHAVIOR_LOG_PROBS_KEY, OLD_LOG_PROBS_KEY, SESSION_WEIGHTS_KEY):
            if key in batch and jnp.shape(batch[key]) != shape:
                raise ValueError(f"{key} has shape {jnp.shape(batch[key])}; a packed column has "
                                 f"the shape of {IDS_KEY}, {shape}")
        # `packed_log_probs` is the scoring seam a subclass may replace; the QK
        # collection MuonClip reads and the routers the balance reads come from the
        # same live forward when asked for.
        routed = self.balance is not None
        distilled = (self.oprd_lambda > 0 and self._distilled(batch)) or self.score_centering
        if qk_stats or routed or watched or amax or distilled:
            policy, scores = self._packed_scores(params, batch, qk_stats=qk_stats, routing=routed,
                                                 watched=watched, progress=progress, amax=amax)
            qk, sown, inspected, recorded = scores.qk, scores.routing, scores.inspected, scores.amax
            hidden = scores.hidden if distilled else None
        else:
            policy = self.packed_log_probs(params, batch, progress=progress)
            qk, sown, inspected, recorded, hidden = None, None, None, None, None
        dtype = at_least_fp32(policy.dtype)
        real = self.real_rows(batch, shape[0])[:, None]
        mask = jnp.where(real, jnp.asarray(batch[RESPONSE_MASK_KEY], dtype), 0)
        behavior = jnp.where(real, jnp.asarray(batch[BEHAVIOR_LOG_PROBS_KEY], dtype), 0)
        proximal = OLD_LOG_PROBS_KEY in batch
        old = jnp.where(real, jnp.asarray(batch[OLD_LOG_PROBS_KEY], dtype), 0) if proximal else behavior
        advantages = jnp.where(real, jnp.asarray(batch[ADVANTAGES_KEY], dtype), 0)
        segments = jnp.where(real, jnp.asarray(batch[SEGMENT_IDS_KEY], jnp.int32), 0)
        weights = batch.get(SESSION_WEIGHTS_KEY)
        kept_weights = None if weights is None else jnp.where(real, jnp.asarray(weights, dtype), 0)
        return _Terms(policy, old, behavior, advantages, mask, segments, kept_weights, proximal, qk, sown,
                      inspected, recorded, hidden)

    def loss(self, variables, batch, step):
        """Compute the policy surrogate over the trainable tokens, plus the KL to the reference.

        The policy's log-probabilities are recomputed from the rollout's own
        ids, so every term uses the tokens that were actually sampled.
        """
        terms = self._terms(variables, batch, qk_stats=step.qk_stats, watched=step.watched is not None,
                            progress=self.progress(step), amax=step.amax)
        mask = terms.mask
        correction = self.behavior_importance
        if isinstance(correction, float) and not terms.proximal:
            raise ValueError(
                "without old_log_probs the ratio is already current over behavior, so a TIS cap "
                "would count the correction twice (verl's bypass mode applies no IS weight); "
                "rescore old_log_probs or give behavior_importance a (low, high) band")
        # Without a proximal rescoring, behavior stands in for the old policy,
        # and the corrections compare the detached current policy with behavior,
        # as verl's compute_policy_loss_bypass_mode does.
        proximal = terms.old if terms.proximal else jax.lax.stop_gradient(terms.policy)
        metrics: dict[str, jax.Array | Pooled] = {}
        keep = jnp.ones_like(mask)
        for name, band, geometric in (("sequence", self.sequence_mask, False),
                                      ("geometric", self.geometric_mask, True)):
            if band is not None:
                rejected = sequence_rejection_mask(proximal, terms.behavior, mask, *band,
                                                   geometric=geometric, segments=terms.segments)
                metrics.update(_over_tokens({f"masked/{name}": masked_mean(1 - rejected, mask)}, mask))
                keep = keep * rejected
        # Weights and diagnostics read every trainable token, as verl's do;
        # rejection reaches the loss through `effective` alone.
        importance = None
        if isinstance(correction, float):
            importance = behavior_importance_weights(proximal, terms.behavior, mask, correction)
        elif isinstance(correction, tuple):
            importance = behavior_band_weights(proximal, terms.behavior, mask, *correction)
            metrics.update(_over_tokens({"masked/band": masked_mean(importance == 0, mask)}, mask))
        cap = correction[1] if isinstance(correction, tuple) else correction
        mismatch = mismatch_metrics(proximal, terms.behavior, mask)
        metrics.update(_over_tokens({f"mismatch/{key}": value for key, value in mismatch.items()}, mask))
        metrics["mismatch/ess"] = EffectiveSize(*weight_sums(proximal, terms.behavior, mask, importance, cap))
        if importance is not None and not terms.proximal:
            # The ratio already carries current over behavior, so the band
            # acts as a keep mask and applies no weight.
            keep = keep * (importance != 0)
            importance = None
        effective = mask * keep
        pg, weights, mass, aux = self.policy_ratio(terms, effective, keep, importance)
        metrics = {"pg": pg, **_over_tokens({f"actor/{k}": v for k, v in aux.items()}, effective), **metrics}
        objective = pg
        if self.beta > 0:
            if step.ema is None:
                raise ValueError(
                    "the KL term reads step.ema, but the objective keeps no EMA; "
                    "a GRPO run with beta above zero always freezes one")
            reference = self.packed_log_probs(step.ema, batch, progress=self.progress(step))
            kl = self.reference_penalty(terms.policy, reference, weights, mass)
            metrics["kl"] = kl
            objective = Ratio(objective.total + self.beta * kl.total, mass)
        if self.score_centering:
            centered, centering = self.centered_scores(variables, batch, terms, effective, keep, importance)
            metrics.update({"centering": Ratio(centered, mass), **centering})
            objective = Ratio(objective.total + centered, mass)
        if self.oprd_lambda > 0:
            weight = self.oprd_weight(step.updates)
            # One weight a step, whichever of its microbatches reads it.
            stated = Ratio(weight, jnp.ones_like(weight))
            metrics["oprd/lambda"] = stated
            if self._distilled(batch):
                distilled, distillation = self.reverse_distillation(
                    variables, batch, terms, effective, keep, importance, active=weight > 0)
                metrics.update({"oprd": Ratio(distilled, mass), **distillation})
                objective = Ratio(objective.total + weight * distilled, mass)
            if (valid := self.admit_at(batch, step.updates)) is not None:
                from jax.core import Tracer
                from jax.experimental import checkify

                check = checkify.debug_check if isinstance(valid, Tracer) else checkify.check
                check(valid, "missing or invalid teacher support before its decay")

                # A plain jit drops diagnostics. Even when every sequence
                # was rejected, propagate invalidity through the unmasked
                # policy so its derivative cannot look like a valid update.
                def invalid(scores):
                    return jnp.sum(scores, dtype=objective.total.dtype) * jnp.nan

                total = jax.lax.cond(valid, lambda _: objective.total, invalid, terms.policy)
                objective = Ratio(total, jnp.where(valid | (mass > 0), mass, 1))
        statistics, effects = objective, None
        if self.balance is not None:
            # The router positions that count are the response tokens the policy's forward reads: a token's
            # input (`[:, :-1]`) whose own target is trained, in a real chain.
            fields = {SEGMENTS_FIELD: terms.segments}
            queries = (slice_sequence(real_slots(fields, mask.shape), None, -1)
                       & (slice_sequence(mask, None, -1) != 0))
            statistics, effects, router_metrics = self.balance.compose(
                variables, objective, terms.routing or {}, batch, queries, fields)
            metrics.update(router_metrics)
        return statistics, Aux[Variables](metrics, qk_stats=terms.qk_stats, effects=effects,
                                          inspected=terms.inspected, amax=terms.amax)

    def oprd_weight(self, updates) -> jax.Array:
        """The reverse distillation's weight after `updates` committed updates: `oprd_lambda`, taken
        linearly to zero over `oprd_decay_steps` where set."""
        if self.oprd_decay_steps is None:
            return jnp.asarray(self.oprd_lambda, jnp.float32)
        left = 1.0 - jnp.asarray(updates, jnp.float32) / self.oprd_decay_steps
        return self.oprd_lambda * jnp.maximum(left, 0.0)

    def distills_at(self, updates: int) -> bool:
        """Whether a call at `updates` committed updates scores the reverse distillation's columns itself
        (`proximal_and_oprd`: the student's `oprd_top_k` top ids and the frozen reference's log-probabilities
        over them): where its weight is above zero (`oprd_weight`, before `oprd_decay_steps`)."""
        return (self.oprd_lambda > 0 and self.oprd_top_k > 0
                and (self.oprd_decay_steps is None or updates < self.oprd_decay_steps))

    @property
    def clocked_admission(self):
        return self._teacher_valid if self.oprd_lambda else None

    def _teacher_valid(self, batch: Batch, updates: jax.Array) -> jax.Array:
        """Only real response tokens need a teacher, and only while the committed clock gives it
        positive weight. The same verdict applies before and after a compiled transform."""
        self._teacher_columns(batch)
        mask = jnp.asarray(batch[RESPONSE_MASK_KEY]) != 0
        trained = self.real_rows(batch, mask.shape[0])[:, None] & mask
        invalid = invalid_support(jnp, batch[DISTILLED_SUPPORT_KEY], batch[TEACHER_LOG_PROBS_KEY],
                                  self._scored_vocab(), allow_zero=False)
        valid = ~jnp.any(trained & invalid)
        if self.oprd_decay_steps is not None:
            valid |= updates >= self.oprd_decay_steps
        return valid

    def _distilled(self, batch) -> bool:
        """A scheduler packs an empty support pair once the teacher has decayed.
        A missing column still fails the same way as in a run with no decay.
        """
        empty = (*jnp.shape(batch[IDS_KEY]), 0)
        return not all(key in batch and jnp.shape(batch[key]) == empty
                       for key in (DISTILLED_SUPPORT_KEY, TEACHER_LOG_PROBS_KEY))

    def proximal_and_oprd(self, params: Variables, teacher_params: Variables, batch, *,
                          progress: Progress = END) -> tuple[jax.Array, jax.Array, jax.Array]:
        """The packed rows' proximal log-probabilities (`packed_log_probs`) beside the reverse distillation's
        columns, from one forward of the student and one of the frozen teacher: each trained token's
        student top `oprd_top_k` ids at `sampling_temperature` (`DISTILLED_SUPPORT_KEY`, -1 elsewhere) and
        the teacher's log-probabilities renormalized over them (`TEACHER_LOG_PROBS_KEY`), `[rows, width, K]`
        beside the ids, the first column, which predicts nothing, padding. The student reads the rows as the
        loss does (their packing, recorded routing and count of passes); the teacher routes on its own, at
        `oprd_teacher_passes` where set. A head's matrix scores them `oprd_chunk_tokens` tokens at a time,
        the teacher's at the student's top ids alone; a head no matrix gives, over its full logits."""
        proximal, scores = self._packed_scores(params, batch, progress=progress)
        ids = jnp.asarray(batch[IDS_KEY], jnp.int32)
        scorer = self.substituted((self._teacher_model,))
        frozen = thaw(teacher_params)
        taught = scorer.token_scores(frozen, ids, coordinates=packed_coordinates(batch), progress=progress)
        trained = jnp.asarray(batch[RESPONSE_MASK_KEY])[:, 1:] != 0
        student, teacher = head_table(self.model, thaw(params)), head_table(scorer.model, frozen)
        if student is not None and teacher is not None:
            top_ids, taught_log_probs = self._distilled_by_heads(student, teacher, scores.hidden,
                                                                 taught.hidden, trained)
        else:
            temperature = self.sampling_temperature
            logits = model_logits(self.model, thaw(params), scores.hidden).astype(jnp.float32) / temperature
            _, top_ids = jax.lax.top_k(logits, min(self.oprd_top_k, logits.shape[-1]))
            top_ids = jnp.where(trained[..., None], top_ids, -1).astype(jnp.int32)
            taught_logits = model_logits(scorer.model, frozen, taught.hidden).astype(jnp.float32)
            chosen = jnp.take_along_axis(taught_logits / temperature, jnp.maximum(top_ids, 0), axis=-1)
            taught_log_probs = jnp.where(trained[..., None], jax.nn.log_softmax(chosen, axis=-1), 0.0)
        rows, _, kept = top_ids.shape
        return (proximal,
                jnp.concatenate([jnp.full((rows, 1, kept), -1, jnp.int32), top_ids], axis=1),
                jnp.concatenate([jnp.zeros((rows, 1, kept), jnp.float32), taught_log_probs], axis=1))

    def _distilled_by_heads(self, student, teacher, hidden: jax.Array, taught: jax.Array, trained: jax.Array
                            ) -> tuple[jax.Array, jax.Array]:
        """`proximal_and_oprd`'s columns over the heads' matrices, `[rows, seq, K]` beside the targets,
        `oprd_chunk_tokens` tokens at a time: the student's logits over its vocabulary (`OutputTable.logits`)
        and their top ids, the teacher's at those ids alone, its matrix's rows for them gathered for the
        block, their scale, bias and softcap the head's own."""
        rows, seq = trained.shape
        kept, temperature = min(self.oprd_top_k, student.vocab), self.sampling_temperature
        chunk = max(1, min(seq, self.oprd_chunk_tokens))
        blocks = -(-seq // chunk)
        # OutputTable owns the selected-row gather, including tied tables
        # held on the host and quantized rows decoded only when read.
        selected = jax.vmap(jax.vmap(lambda x, ids: teacher.columns(x, ids, temperature=temperature)))

        def blocked(values, *, fill):
            padded = jnp.pad(values, [(0, 0), (0, blocks * chunk - seq)] + [(0, 0)] * (values.ndim - 2),
                             constant_values=fill)
            return padded.reshape(rows, blocks, chunk, *values.shape[2:]).swapaxes(0, 1)

        def block(_, piece):
            mine, theirs, live = piece
            _, top = jax.lax.top_k(student.logits(mine, temperature=temperature), kept)
            top = jnp.where(live[..., None], top, -1)
            chosen = jnp.maximum(top, 0)
            logits = selected(theirs, chosen)
            log_probs = jnp.where(live[..., None], jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1),
                                  0.0)
            return None, (top.astype(jnp.int32), log_probs)

        _, (top_ids, log_probs) = jax.lax.scan(block, None, (blocked(hidden, fill=0), blocked(taught, fill=0),
                                                             blocked(trained, fill=False)))

        def joined(stacked):
            return stacked.swapaxes(0, 1).reshape(rows, blocks * chunk, kept)[:, :seq]

        return joined(top_ids), joined(log_probs)

    @staticmethod
    def _teacher_columns(batch: Batch) -> None:
        """Check shapes before reduction so a teacher score cannot broadcast over different ids."""
        missing = [key for key in (DISTILLED_SUPPORT_KEY, TEACHER_LOG_PROBS_KEY) if key not in batch]
        if missing:
            raise ValueError(f"oprd_lambda distills within each token's student top-K support toward its "
                             f"teacher, which the batch's {missing} columns carry")
        expected = jnp.shape(batch[IDS_KEY])
        shapes = {key: jnp.shape(batch[key]) for key in (DISTILLED_SUPPORT_KEY, TEACHER_LOG_PROBS_KEY)}
        if len(set(shapes.values())) != 1 or any(len(shape) != 3 or shape[:2] != expected
                                                 for shape in shapes.values()):
            raise ValueError(f"the support columns are each [rows, width, K] beside {IDS_KEY}, {expected}, "
                             f"one teacher log-probability an id; got {shapes}")
        if not jnp.issubdtype(batch[DISTILLED_SUPPORT_KEY].dtype, jnp.integer):
            raise ValueError("teacher support ids must be integers")

    def reverse_distillation(self, variables: Variables, batch, terms: _Terms, effective: jax.Array,
                             keep: jax.Array, importance=None, *, active: jax.Array
                             ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Project each trained token's policy ascent toward the teacher, over its named support."""
        self._teacher_columns(batch)
        ascent, targets = self._ascent(batch, terms, effective, keep, importance)
        ids = jnp.asarray(batch[DISTILLED_SUPPORT_KEY], jnp.int32)
        support = slice_sequence(jnp.where(active & (terms.mask != 0)[..., None], ids, -1), 1)
        teacher = slice_sequence(jnp.asarray(batch[TEACHER_LOG_PROBS_KEY]), 1)
        return self._over_head(variables, terms, oprd_surrogate_loss, logits_oprd_surrogate_loss, targets,
                               support, teacher, ascent)

    def _scored_vocab(self) -> int | None:
        """Policy's declared scored logits width (`CausalTransformer.output_vocab` when set, else
        `vocab_size`; row 18750)."""
        return logits_width(self.model) if isinstance(self.model, LogitsWidth | StatesVocabulary) else None

    def admit(self, batch: Batch) -> None:
        """`Objective.admit`, and under score centering each trained sampled id's sampler head of finite mass
        within the policy's scored vocabulary (`sessions.centered_heads`; rows 17793, 18750)."""
        super().admit(batch)
        if self.score_centering:
            centered_heads(batch, vocab_size=self._scored_vocab())

    def admit_shapes(self, batch: Batch) -> None:
        """Validate post-`DeviceStep` centered-head column presence and shapes (`check_inputs`, row 18751)."""
        super().admit_shapes(batch)
        if self.score_centering:
            centered_heads_schema(batch)
        if self.oprd_lambda:
            self._teacher_columns(batch)

    def admit_device(self, batch: Batch) -> jax.Array | None:
        """Validate post-`DeviceStep` centered-head values inside the compiled step (rows 18750, 18751)."""
        return centered_heads_valid(batch, vocab_size=self._scored_vocab()) if self.score_centering else None

    def centered_scores(self, variables: Variables, batch, terms: _Terms, effective: jax.Array,
                        keep: jax.Array, importance=None) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Score centering's correction summed over the trained tokens and its stats
        (`chunked.centered_score_loss`, over the full logits of a head no matrix gives): each token's ascent
        the policy term's (`policy_ratio`'s total's) negative derivative in its log-probability, so it moves
        as its method, aggregation, masks and importance weigh it."""
        missing = [key for key in (HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY) if key not in batch]
        if missing:
            raise ValueError(f"score_centering reads each sampled id's sampler head, which the batch's "
                             f"{missing} columns carry: roll out under Sampling(head=K)")
        ascent, targets = self._ascent(batch, terms, effective, keep, importance)
        # The head recorded at the column of the id it drew.
        heads = slice_sequence(jnp.asarray(batch[HEAD_IDS_KEY], jnp.int32), 1)
        sampler = slice_sequence(jnp.asarray(batch[HEAD_LOG_PROBS_KEY]), 1)
        return self._over_head(variables, terms, centered_score_loss, logits_centered_score_loss, targets,
                               heads, sampler, slice_sequence(terms.policy, 1), ascent)

    def _ascent(self, batch, terms: _Terms, effective: jax.Array, keep: jax.Array, importance
                ) -> tuple[jax.Array, jax.Array]:
        """Each trained token's ascent in its log-probability, the policy term's (`policy_ratio`'s total's)
        negative derivative in it, held still, and its id, -1 for a token the term does not train: at the
        columns whose states predict them (`onto_ids`: the state at column t - 1 predicts the id at t)."""
        ids = jnp.asarray(batch[IDS_KEY], jnp.int32)

        def total(policy):
            return self.policy_ratio(terms._replace(policy=policy), effective, keep, importance)[0].total

        ascent = slice_sequence(jax.lax.stop_gradient(-jax.grad(total)(terms.policy)), 1)
        return ascent, jnp.where(slice_sequence(effective, 1) != 0, slice_sequence(ids, 1), -1)

    def _over_head(self, variables: Variables, terms: _Terms, blocked, whole, *operands):
        """A term over the policy's states read through its head, at `sampling_temperature`: `blocked` over
        the head's matrix a block of tokens at a time, or `whole` over the full logits of a head no matrix
        gives."""
        head = head_table(self.model, variables)
        if head is not None:
            return blocked(terms.hidden, head, *operands, temperature=self.sampling_temperature)
        return whole(model_logits(self.model, variables, terms.hidden), *operands,
                     temperature=self.sampling_temperature)

    def policy_ratio(self, terms: _Terms, effective: jax.Array, keep: jax.Array, importance=None
                     ) -> tuple[Ratio, jax.Array, jax.Array, dict[str, jax.Array]]:
        """The method's policy term as the loss reduces it (`Ratio`), each token's weight, the mass and
        the actor metrics, over `effective`, the trained tokens `keep` admits, each term scaled by the
        behavior `importance` where given: the policy loss's per-token terms (`_policy_terms`) under
        the aggregation (`_weights`)."""
        per_token, aux = self._policy_terms(terms, effective)
        if importance is not None:
            per_token = per_token * importance
        weights = self._weights(terms, effective, keep)
        # The session weights' sum is their count.
        mass = jax.lax.stop_gradient(fp32_sum(weights, tuple(range(weights.ndim))))
        if self.aggregation_tokens is not None:
            # The constant aggregation: each session's sum over the constant, averaged over the sessions
            # (their session weights sum to their count), a kept token weighing one over the constant.
            weights = effective.astype(weights.dtype) / self.aggregation_tokens
        if self.policy_loss in ("gspo", "gmpo"):
            # A sequence's tokens share its term: summed once a sequence, as its paper's form sums it.
            total = sequence_sum(per_token, weights, terms.segments)
        else:
            total, _ = weighted_total(per_token, weights)
        return Ratio(total, mass), weights, mass, aux

    def _policy_terms(self, terms: _Terms, mask: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        """The chosen surrogate's per-token terms and verl's three actor metrics."""
        if self.policy_loss == "cispo":
            return cispo_terms(terms.policy, terms.old, terms.advantages, mask,
                               self.epsilon_low, self.epsilon_high)
        if self.policy_loss == "gmpo":
            return gmpo_terms(terms.policy, terms.old, terms.advantages, mask, terms.segments,
                              self.epsilon_low, self.epsilon_high)
        if self.policy_loss == "reinforce":
            return reinforce_terms(terms.policy, terms.advantages, mask)
        if self.policy_loss == "gspo":
            ratio = sequence_log_ratio(terms.policy, terms.old, mask, terms.segments)
            per_token, aux = clipped_surrogate_terms(ratio, terms.advantages, mask,
                                                     self.epsilon_low, self.epsilon_high, dual_clip=None)
            aux["ppo_kl"] = masked_mean(-token_log_ratio(terms.policy, terms.old), mask)
            return per_token, aux
        return clipped_surrogate_terms(token_log_ratio(terms.policy, terms.old), terms.advantages, mask,
                                       epsilon_low=self.epsilon_low, epsilon_high=self.epsilon_high,
                                       dual_clip=self.dual_clip)

    def _weights(self, terms: _Terms, effective: jax.Array, keep: jax.Array) -> jax.Array:
        """Each token's share of the loss mass under the chosen aggregation.

        Token-mean weighs every kept token 1. Session-mean weighs it one
        over its session's trainable count, the batch's own `session_weights`;
        rejected sequences drop out of the numerator and the mass alike.
        """
        effective = effective.astype(at_least_fp32(terms.policy.dtype))
        if self.aggregation == "token-mean":
            return effective
        if terms.session_weights is None:
            raise ValueError(f"{self.aggregation} aggregation reads {SESSION_WEIGHTS_KEY} from pack")
        return terms.session_weights * keep * (effective != 0)

    def validation_loss(self, variables, batch, step):
        """Score the source prompts' NLL, not the surrogate's rollout-only fields."""
        return self._validation_scores(variables, batch, step)[0]

    def _validation_scores(self, params, batch, step):
        """The prompts' NLL with the per-token scores it is the mean of."""
        scores = self._evaluation_scores(params, batch, step)
        return self.row_mean(scores.losses, batch, weights=scores.weights), scores

    def _evaluation_scores(self, params, batch, step) -> TokenScores:
        """The prompts' per-token scores.

        Prompts are left-padded, so a row's real tokens are its last
        `prompt_length` columns. Each row's score is its shifted cross entropy
        with those real tokens as the weights; padding neither predicts nor
        counts.
        """
        params = thaw(params)
        prompts = jnp.asarray(batch[PROMPT_KEY])
        lengths = jnp.asarray(batch[LENGTH_KEY]).reshape(-1)
        if prompts.shape[1] < 2:
            raise ValueError(
                f"a prompt needs two tokens to score one target, got {prompts.shape[1]}")
        padding = prompts.shape[1] - lengths
        aligned = rotate_rows(prompts, padding)
        aligned_in, aligned_out = slice_sequence(aligned, None, -1), slice_sequence(aligned, 1)
        read = final_read(self.model, params, aligned_in, train=False)
        losses, predicted, _ = self.head_terms(self.model, params, read, aligned_out, predict=True)
        assert predicted is not None
        correct, _ = _unpadded(predicted == aligned_out, padding)
        losses, valid = _unpadded(losses, padding)
        return TokenScores(losses=losses, weights=valid.astype(losses.dtype), correct=correct)

