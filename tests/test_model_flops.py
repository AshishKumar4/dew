"""Analytical counts on real rows, composed by the objective, not the HLO.

Closed-form arithmetic catches padded lengths, total-expert instead of
active-expert counts, omitted loop passes, accidental remat duplication,
packed documents treated as one attention square, and a vocabulary head
incorrectly charged to a decision model.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core as jaxpr_core
from model_support import attending
from recording import RecordingTracker

from dew.data.dataset import Loader
from dew.decision.head import DecisionHead, JointSchemaHead
from dew.decision.inputs import DecisionInputs
from dew.nn.flops import delta_flops, ssd_flops
from dew.nn.kda import KimiDeltaAttention
from dew.nn.kernels.generation import assumed, chosen
from dew.nn.kernels.recurrence_chunk import recurrent_delta_rule
from dew.nn.linear import GatedDeltaNet, recurrent_gated_delta_rule
from dew.nn.mixers.mamba import Mamba, selective_scan
from dew.nn.mixers.mamba2 import Mamba2, recurrent_ssd
from dew.nn.mla import MultiHeadLatentAttention


def test_a_sampled_pass_runs_rows_each_carry_their_own_share_of_its_batchs_work():
    """A run drawing its pass count per microbatch (`prepare_counts`'s `counts`) counts each real row at its
    own work's share of its batch's, a row of more real tokens the more, the batch's whole kept: a microbatch
    sums its own rows' at the count it runs (`step_counts`), where an even share counted every row at the
    batch's mean."""
    from reference_error import assert_within_roundings

    from dew.batch import TEXT_KEY, TRAINING_FLOPS
    from dew.data.dataset import take_batch
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training.model_flops import prepare_counts

    model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=2, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=64, dtype="float32")
    objective = LMObjective(model, 32, pad_id=0)
    ids = np.ones((2, 33), np.int32)
    ids[1, 9:] = 0  # the second row's real tokens, 9 of its 33, the rest padding
    batch = {TEXT_KEY: ids}
    counted = prepare_counts(objective, batch, count_model=True, counts=[objective])[TRAINING_FLOPS][:, 0]
    whole = objective.training_flops(None, batch)
    own = np.asarray([objective.training_flops(None, take_batch(batch, slice(row, row + 1)))
                      for row in range(2)])
    assert own[0] > own[1], own
    assert_within_roundings(counted, whole * own / own.sum(), roundings=2, dtype=np.float32)
    _check_grpo_scorer_flops(model, assert_within_roundings)
    _check_dpo_and_ppo_scorer_flops(model)
    _check_rl_fork_and_head_capabilities(model)


def _grpo_test_batch(width: int = 12):
    """Packed 2-row GRPO batch: row 0 has 10 real tokens (4 response), row 1 has 6 (2 response)."""
    from dew.objectives.rl.sessions import (
        ADVANTAGES_KEY,
        BEHAVIOR_LOG_PROBS_KEY,
        IDS_KEY,
        POSITIONS_KEY,
        RESPONSE_MASK_KEY,
        SEGMENT_IDS_KEY,
    )

    ids = np.zeros((2, width), np.int32)
    segs = np.zeros((2, width), np.int32)
    pos = np.zeros((2, width), np.int32)
    resp = np.zeros((2, width), np.float32)
    ids[0, :10], segs[0, :10], pos[0, :10], resp[0, 6:10] = 1, 1, np.arange(10), 1.0
    ids[1, :6], segs[1, :6], pos[1, :6], resp[1, 4:6] = 2, 1, np.arange(6), 1.0
    return {
        IDS_KEY: ids, SEGMENT_IDS_KEY: segs, POSITIONS_KEY: pos, RESPONSE_MASK_KEY: resp,
        ADVANTAGES_KEY: np.ones((2, width), np.float32),
        BEHAVIOR_LOG_PROBS_KEY: -np.ones((2, width), np.float32),
    }


def _check_grpo_scorer_flops(model, assert_within_roundings) -> None:
    """Verify GRPO (plain, beta > 0 reference, non-unit sampling_temperature, support replay,
    score_centering K+1, OPRD K) FLOP accounting and `prepare_counts` integration."""
    from jax._src.interpreters.partial_eval import dce_jaxpr

    from dew.batch import TRAINING_FLOPS
    from dew.nn.flops import MissingFlopsCount, _program_flops, counted_flops, projection_flops
    from dew.objectives.rl import GRPOObjective
    from dew.objectives.rl.sessions import (
        DISTILLED_SUPPORT_KEY,
        HEAD_IDS_KEY,
        HEAD_LOG_PROBS_KEY,
        RESPONSE_MASK_KEY,
        SUPPORT_COLUMNS_KEY,
        SUPPORT_KEY,
        TEACHER_LOG_PROBS_KEY,
    )
    from dew.training.model_flops import prepare_counts

    width = 12
    base_batch = _grpo_test_batch(width)
    plain = GRPOObjective(model, width - 1)
    lengths = np.array([10, 6], np.int64)
    trunk_fwd = counted_flops(model, lengths)
    head_fwd = model.logits_flops(lengths)
    assert np.array_equal(plain.scored_tokens(base_batch), np.array([4, 2], np.int64))
    assert plain.model_flops(None, base_batch) == trunk_fwd + head_fwd
    assert plain.training_flops(None, base_batch) == 3.0 * (trunk_fwd + head_fwd)
    prepared = prepare_counts(plain, base_batch, count_model=True)
    assert_within_roundings(np.sum(prepared[TRAINING_FLOPS]), plain.training_flops(None, base_batch),
                            roundings=2, dtype=np.float32)

    with_beta = GRPOObjective(model, width - 1, beta=0.05)
    assert with_beta.model_flops(None, base_batch) == 2.0 * (trunk_fwd + head_fwd)
    assert with_beta.training_flops(None, base_batch) == 4.0 * (trunk_fwd + head_fwd)

    # Long-prompt / short-response batch still contracts every live next-token state, and non-unit
    # `sampling_temperature` replaces untempered losses before any read (1 live full head, not 2).
    long_prompt = {**base_batch, RESPONSE_MASK_KEY: np.zeros_like(base_batch[RESPONSE_MASK_KEY])}
    long_prompt[RESPONSE_MASK_KEY][0, 9] = 1.0
    long_prompt[RESPONSE_MASK_KEY][1, 5] = 1.0
    tempered = GRPOObjective(model, width - 1, beta=0.05, sampling_temperature=0.7)
    assert plain.model_flops(None, long_prompt) == plain.model_flops(None, base_batch)
    assert tempered.model_flops(None, base_batch) == 2.0 * (trunk_fwd + head_fwd)
    assert tempered.training_flops(None, base_batch) == 4.0 * (trunk_fwd + head_fwd)
    params = jax.eval_shape(model.init, jax.random.key(0), jnp.ones((1, width - 1), jnp.int32))
    unit_j = jax.make_jaxpr(plain.packed_log_probs)(params, long_prompt).jaxpr
    temp_j = jax.make_jaxpr(GRPOObjective(model, width - 1, sampling_temperature=0.7).packed_log_probs)(
        params, long_prompt).jaxpr
    assert _program_flops(dce_jaxpr(temp_j, [True])[0]) == _program_flops(dce_jaxpr(unit_j, [True])[0])

    sup_cols = np.full((2, 6), -1, np.int32)
    sup_cols[0, :4] = [6, 6, 7, 8]
    sup_cols[1, :2] = [4, 5]
    sup_batch = {**base_batch, SUPPORT_KEY: np.ones((2, 6), np.int32), SUPPORT_COLUMNS_KEY: sup_cols}
    sup_fwd = projection_flops(np.array([4, 2], np.int64), model.emb_features, 1)
    assert plain.model_flops(None, sup_batch) == trunk_fwd + head_fwd + sup_fwd
    assert plain.training_flops(None, sup_batch) == 3.0 * (trunk_fwd + head_fwd + sup_fwd)

    centered = GRPOObjective(model, width - 1, score_centering=True)
    with pytest.raises(MissingFlopsCount):
        centered.training_flops(None, base_batch)
    k_head = 4
    head_ids = np.full((2, width, k_head), -1, np.int32)
    head_ids[0, 6:10, :] = np.arange(k_head)
    head_ids[1, 4:6, :2] = [0, 1]
    center_batch = {**base_batch, HEAD_IDS_KEY: head_ids,
                    HEAD_LOG_PROBS_KEY: np.full((2, width, k_head), -1.0, np.float32)}
    center_fwd = projection_flops(np.array([4 * (k_head + 1), 2 * (2 + 1)], np.int64), model.emb_features, 1)
    assert centered.model_flops(None, center_batch) == trunk_fwd + head_fwd + center_fwd
    assert centered.training_flops(None, center_batch) == 3.0 * (trunk_fwd + head_fwd + center_fwd)

    oprd = GRPOObjective(model, width - 1, oprd_lambda=0.5)
    with pytest.raises(MissingFlopsCount):
        oprd.training_flops(None, base_batch)
    dist_ids = np.full((2, width, 3), -1, np.int32)
    dist_ids[0, 6:10, :] = [1, 2, 3]
    dist_ids[1, 4:6, :2] = [1, 2]
    oprd_batch = {**base_batch, DISTILLED_SUPPORT_KEY: dist_ids,
                  TEACHER_LOG_PROBS_KEY: np.full((2, width, 3), -1.0, np.float32)}
    oprd_fwd = projection_flops(np.array([12, 4], np.int64), model.emb_features, 1)
    assert oprd.model_flops(None, oprd_batch) == trunk_fwd + head_fwd + oprd_fwd
    assert oprd.training_flops(None, oprd_batch) == 3.0 * (trunk_fwd + head_fwd + oprd_fwd)


def _check_dpo_and_ppo_scorer_flops(model) -> None:
    """Verify DPO (shared-prefix packed and halved) and PPO (actor + ValueHead critic) FLOP
    accounting including fork visibility and live full-head rows."""
    from flax import linen as nn

    from dew.data.preferences import windows
    from dew.nn.flops import MissingFlopsCount, counted_flops, forked_flops, projection_flops
    from dew.objectives.rl import DPOObjective, GRPOObjective, PPOObjective, ValueHead

    pair = {"chosen": [1, 2, 3, 4, 5, 6], "rejected": [1, 2, 3, 7, 8],
            "chosen_mask": [0, 0, 0, 1, 1, 1], "rejected_mask": [0, 0, 0, 1, 1]}
    dpo_packed = DPOObjective(model, 12, beta=0.1)
    packed_win = windows([pair, pair], 13, inputs=16)
    p_len, p_anc = dpo_packed._document_geometry(packed_win)
    p_head = dpo_packed._head_lengths(packed_win)
    p_tgt = dpo_packed.scored_tokens(packed_win)
    assert p_anc.sum() > 0 and p_len.sum() > p_tgt.sum() > 0
    assert int(p_head.sum()) != int(p_len.sum()), (p_head, p_len)
    # Shared-prompt DPO adds exact prompt*branch QK/AV pairs and charges head by gathered target edges.
    p_extra = model.num_layers * 2.0 * model.num_heads * (2 * model.head_dim) * float(
        np.sum(p_anc * p_len))
    p_one = forked_flops(model, p_len, p_anc) + model.logits_flops(p_head)
    assert p_one == counted_flops(model, p_len) + p_extra + model.logits_flops(p_head)
    assert dpo_packed.model_flops(None, packed_win) == 2.0 * p_one
    assert dpo_packed.training_flops(None, packed_win) == 4.0 * p_one

    # Row 19120: unshared packed windows (`share=False`, `finals > 1`) count relocated completion finals.
    unshared_win = windows([pair, pair], 13, inputs=24, share=False)
    u_tgt = dpo_packed.scored_tokens(unshared_win)
    assert int(u_tgt.sum()) == 2 * (sum(pair["chosen_mask"]) + sum(pair["rejected_mask"])), u_tgt

    dpo_halved = DPOObjective(model, 12, beta=0.1, segments=1)
    halved_win = windows([pair, pair], 13, segments=1)
    h_len, h_anc = dpo_halved._document_geometry(halved_win)
    h_head = dpo_halved._head_lengths(halved_win)
    h_tgt = dpo_halved.scored_tokens(halved_win)
    h_one = forked_flops(model, h_len, h_anc) + model.logits_flops(h_head)
    assert h_tgt.shape == (2,) and h_len.sum() > h_tgt.sum() > 0
    assert dpo_halved.model_flops(None, halved_win) == 2.0 * h_one
    assert dpo_halved.training_flops(None, halved_win) == 4.0 * h_one

    width = 12
    base_batch = _grpo_test_batch(width)
    lengths = np.array([10, 6], np.int64)
    trunk_fwd = counted_flops(model, lengths)
    with_beta = GRPOObjective(model, width - 1, beta=0.05)
    critic = ValueHead(model)
    ppo = PPOObjective(model, width - 1, critic=critic, beta=0.05)
    critic_fwd = trunk_fwd + projection_flops(lengths, model.emb_features, 1)
    assert ppo.model_flops(None, base_batch) == with_beta.model_flops(None, base_batch) + critic_fwd
    assert ppo.training_flops(None, base_batch) == (
        with_beta.training_flops(None, base_batch) + 3.0 * critic_fwd)

    class _UncountedCritic(nn.Module):
        @nn.compact
        def __call__(self, tokens, **_):
            return jnp.zeros(tokens.shape, jnp.float32)

    with pytest.raises(MissingFlopsCount):
        PPOObjective(model, width - 1, critic=_UncountedCritic()).training_flops(None, base_batch)


def _check_rl_fork_and_head_capabilities(model) -> None:
    """Verify shared-prompt GRPO/PPO fork visibility, frozen FP8 / packed ternary head fallback
    to full logits, and full-only `CountedLogits` protocol preservation."""
    from flax import linen as nn

    from dew.batch import TEXT_KEY
    from dew.nn.backbones import CausalTransformer
    from dew.nn.flops import counted_flops
    from dew.nn.kernels.formats import TernaryWeights
    from dew.nn.protocols import CountedLogits, CountedSelectedLogits
    from dew.objectives.lm import LMObjective
    from dew.objectives.rl import GRPOObjective, PPOObjective, ValueHead
    from dew.objectives.rl.sessions import (
        ADVANTAGES_KEY,
        BEHAVIOR_LOG_PROBS_KEY,
        FORK_PARENTS_KEY,
        IDS_KEY,
        POSITIONS_KEY,
        RESPONSE_MASK_KEY,
        SEGMENT_IDS_KEY,
        SUPPORT_COLUMNS_KEY,
        SUPPORT_KEY,
    )
    from dew.quantization import QUANTIZATION, InputQuantization

    # 1. Shared-prompt GRPO + PPO (`FORK_PARENTS_KEY`): doc 1 prompt (4 tok), docs 2 & 3 continuations (3, 2).
    width = 10
    segs = np.asarray([[1, 1, 1, 1, 2, 2, 2, 3, 3, 3]], np.int32)
    pos = np.asarray([[0, 1, 2, 3, 4, 5, 6, 4, 5, 6]], np.int32)
    resp = np.asarray([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], np.float32)
    fork_batch = {
        IDS_KEY: np.ones((1, width), np.int32), SEGMENT_IDS_KEY: segs, POSITIONS_KEY: pos,
        RESPONSE_MASK_KEY: resp, ADVANTAGES_KEY: np.ones((1, width), np.float32),
        BEHAVIOR_LOG_PROBS_KEY: -np.ones((1, width), np.float32),
        FORK_PARENTS_KEY: np.asarray([[0, 1, 1]], np.int32),
    }
    plain_batch = {k: v for k, v in fork_batch.items() if k != FORK_PARENTS_KEY}
    grpo = GRPOObjective(model, width - 1)
    ppo = PPOObjective(model, width - 1, critic=ValueHead(model))
    # Before trailing shift (`:-1`), doc 1 has 4 tokens, doc 2 has 3, doc 3 has 2 -> 4*3 + 4*2 = 20 pairs.
    # Row 19212: unforked packed rows project all 9 real hidden states (including doc-end states before the
    # next doc or padding), while forked batches with a trailing padding slot gather only valid target edges
    # (8 vs 9 trunk tokens) and keep PPO's critic on trunk lengths.
    fork_delta = model.num_layers * 2.0 * model.num_heads * (2 * model.head_dim) * (4 * 3 + 4 * 2)
    assert grpo.model_flops(None, fork_batch) == grpo.model_flops(None, plain_batch) + fork_delta
    assert ppo.model_flops(None, fork_batch) == ppo.model_flops(None, plain_batch) + 2.0 * fork_delta
    grpo_beta = GRPOObjective(model, width - 1, beta=0.05)
    assert grpo_beta.model_flops(None, fork_batch) == (
        grpo_beta.model_flops(None, plain_batch) + 2.0 * fork_delta)
    padded_segs = np.asarray([[1, 1, 1, 1, 2, 2, 2, 3, 3, 0]], np.int32)
    padded_fork = {**fork_batch, SEGMENT_IDS_KEY: padded_segs}
    padded_plain = {**plain_batch, SEGMENT_IDS_KEY: padded_segs}
    padded_head_drop = (
        model.logits_flops(np.array([9], np.int64)) - model.logits_flops(np.array([8], np.int64)))
    assert grpo.model_flops(None, padded_fork) == (
        grpo.model_flops(None, padded_plain) + fork_delta - padded_head_drop)
    assert ppo.model_flops(None, padded_fork) == (
        ppo.model_flops(None, padded_plain) + 2.0 * fork_delta - padded_head_drop)
    assert grpo_beta.model_flops(None, padded_fork) == (
        grpo_beta.model_flops(None, padded_plain) + 2.0 * (fork_delta - padded_head_drop))
    _check_node_perturbation_flops(model, width)

    # 2. Frozen FP8 and packed ternary `lm_head` lack `OutputTable`, so selected-head falls back to full.
    untied = CausalTransformer(vocab_size=32, emb_features=256, num_layers=1, num_heads=4, head_dim=64,
                               mlp_features=256, max_seq_len=16, tie_embeddings=False, dtype="float32")
    fp8_model = InputQuantization(frozen_fp8=("lm_head",), measured_on="sm100").apply(untied)
    lens, cols = np.array([9], np.int64), np.array([2], np.int64)
    assert fp8_model.selected_logits_flops(lens, cols) == untied.logits_flops(lens)
    assert untied.selected_logits_flops(lens, cols) < untied.logits_flops(lens)
    sup_batch = {**plain_batch, SUPPORT_KEY: np.ones((1, 2), np.int32),
                 SUPPORT_COLUMNS_KEY: np.asarray([[5, 6]], np.int32)}
    tern_vars = {"params": {}, QUANTIZATION: {
        "lm_head": {"kernel": TernaryWeights.of(np.ones((256, 32), np.float32))}}}
    tern_grpo = GRPOObjective(untied, width - 1, variables=tern_vars)
    head_plain = np.array([9], np.int64)
    assert tern_grpo.model_flops(None, sup_batch) == counted_flops(untied, np.array([4, 3, 2], np.int64)) + (
        2.0 * untied.logits_flops(head_plain))
    # Support-empty microbatch (`columns == -1`) still pays the full fallback head on ineligible heads,
    # while an eligible `OutputTable` head charges 0 extra support FLOPs when `entries == 0`.
    empty_sup = {**plain_batch, SUPPORT_KEY: np.zeros((1, 2), np.int32),
                 SUPPORT_COLUMNS_KEY: np.full((1, 2), -1, np.int32)}
    base_untied = counted_flops(untied, np.array([4, 3, 2], np.int64)) + untied.logits_flops(head_plain)
    assert GRPOObjective(untied, width - 1).model_flops(None, empty_sup) == base_untied
    assert tern_grpo.model_flops(None, empty_sup) == base_untied + untied.logits_flops(head_plain)
    assert GRPOObjective(fp8_model, width - 1).model_flops(None, empty_sup) == (
        base_untied + untied.logits_flops(head_plain))

    # Full-only `CountedLogits` models stay valid for language-model and policy objectives.
    class _FullOnlyHead(nn.Module):
        def __call__(self, x, **_):
            return x

        @nn.nowrap
        def model_flops(self, lengths) -> float:
            return float(16 * np.sum(lengths))

        @nn.nowrap
        def logits_flops(self, lengths) -> float:
            return float(64 * np.sum(lengths))

    full_only = _FullOnlyHead()
    assert isinstance(full_only, CountedLogits) and not isinstance(full_only, CountedSelectedLogits)
    assert LMObjective(full_only, width - 1).model_flops(None, {TEXT_KEY: np.ones((1, width), np.int32)}) > 0
    assert GRPOObjective(full_only, width - 1).model_flops(None, sup_batch) == (
        16 * 9 + 2 * 64 * 9)


def _check_node_perturbation_flops(model, width: int) -> None:
    """Row 19210: `NodePerturbation` counts clean objective + clean capture + `2 * draws` jitter + active
    `2 * weight_draws` weight-space passes rather than disabling MFU with `MissingFlopsCount`."""
    from flax import linen as nn

    from dew.batch import TEXT_KEY
    from dew.inputs import Field, InputSpec
    from dew.objectives.lm import LMObjective
    from dew.objectives.perturbation import NodePerturbation
    from dew.objectives.supervised import Supervised

    class _ForwardLM(NodePerturbation, LMObjective):
        pass

    lm_batch = {TEXT_KEY: np.ones((1, width), np.int32)}
    lm_fwd = LMObjective(model, width - 1).model_flops(None, lm_batch)
    fwd_lm = _ForwardLM(model, width - 1, draws=4, weight_draws=2, sigma=0.1)
    fwd_lm_more = _ForwardLM(model, width - 1, draws=6, weight_draws=5, sigma=0.1)
    assert fwd_lm.training_flops(None, lm_batch) == 14.0 * lm_fwd
    assert fwd_lm_more.training_flops(None, lm_batch) == 24.0 * lm_fwd

    class _DenseOnly(nn.Module):
        @nn.compact
        def __call__(self, x, train: bool = False):
            del train
            return nn.Dense(4)(x)

    class _NormedDense(nn.Module):
        @nn.compact
        def __call__(self, x, train: bool = False):
            del train
            return nn.Dense(4)(nn.LayerNorm()(x))

    class _CountedSupervised(NodePerturbation, Supervised):
        pass

    sup_in = {"x": np.ones((2, 4), np.float32), "y": np.ones((2, 4), np.float32)}
    dense_obj = _CountedSupervised(
        _DenseOnly(), lambda o, b: jnp.sum((o - b["y"]) ** 2, -1), inputs=InputSpec(Field("x", (4,))),
        work=lambda _b: 100.0, draws=3, weight_draws=5)
    normed_obj = _CountedSupervised(
        _NormedDense(), lambda o, b: jnp.sum((o - b["y"]) ** 2, -1), inputs=InputSpec(Field("x", (4,))),
        work=lambda _b: 100.0, draws=3, weight_draws=5)
    # `work` declares a training step's forward and backward: one forward is a third of it.
    assert dense_obj.training_flops(None, sup_in) == (2 + 2 * 3) * (100.0 / 3)
    assert normed_obj.training_flops(None, sup_in) == (2 + 2 * 3 + 2 * 5) * (100.0 / 3)


def test_a_world_model_run_reports_its_updates_gradient_programs_work():
    """A Dreamer run's train/flops is its update's work as the program differentiating its loss runs it, the
    independent count of that program's products: the world model's forward and backward on the replayed
    windows, the imagination's rollout without a backward through the stopped world model."""
    import optax
    from test_dreamer import tiny

    from dew.objectives.base import Step
    from dew.objectives.rl.dreamer import DreamerV3Objective
    from dew.training import Trainer

    rng = np.random.default_rng(0)
    batch = {"observation": rng.normal(size=(8, 6, 1)).astype(np.float32),
             "action": rng.uniform(-1, 1, (8, 6, 1)).astype(np.float32),
             "reward": rng.normal(size=(8, 6)).astype(np.float32), "first": np.zeros((8, 6), bool),
             "last": np.zeros((8, 6), bool), "terminal": np.zeros((8, 6), bool)}
    objective = DreamerV3Objective(tiny())
    variables = objective.init(jax.random.key(0))
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(0), ema=None)
    rest = {name: value for name, value in variables.items() if name != "params"}

    def gradient(params, rest, batch):
        def loss(params):
            return objective.scalar_loss({**rest, "params": params}, batch, step)[0]

        return jax.grad(loss)(params)

    tracker = RecordingTracker()
    data = Loader(train=lambda partition: itertools.repeat(batch), val=None, records=8, batch=8)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(1), tracker=tracker)
    trainer.fit(data, steps=2, log_every=2)
    reported = next(scalars["train/flops"] for _, scalars in tracker.scalars if "train/flops" in scalars)
    assert reported == forward_products(gradient, variables["params"], rest, batch)


def forward_products(function, *operands, state_mac: bool = False):
    """Independent shape count of forward dots/convolutions, not an HLO estimate.

    Elementwise ops and normalization are excluded, so no tolerance can
    hide a missing Dense. Noncausal, unpadded fixtures make attention's
    logical product equal its executed product; chunked recurrence model
    FLOPs instead follow their documented algorithm-independent formula.
    The forward is traced as on a CPU, on every device, its attention on
    the reference path (`generation.chosen`): a GPU's kernels are custom
    calls, whose products no jaxpr shows, and the attention template's
    plain-JAX walk, which a CPU runs for a call of key validity, pads the
    call to whole blocks, products beyond its own.
    """
    with assumed("cpu"), chosen(attention="reference"):
        traced = jax.make_jaxpr(function)(*operands)
    return float(jaxpr_products(traced, state_mac=state_mac))


def executed(cond) -> list:
    """The branches of `cond` a run may take: of a platform choice (`jax.lax.platform_dependent`), the
    one an accelerator runs."""
    platforms = cond.params.get("branches_platforms")
    if platforms is None:
        return list(cond.params["branches"])
    return [cond.params["branches"][next(index for index, names in enumerate(platforms)
                                         if names is None or "cuda" in names)]]


def jaxpr_products(graph, *, state_mac=False):
    """Count a scan body once per iteration, and one executed cond branch: of a platform choice
    (`jax.lax.platform_dependent`), the branch an accelerator runs, the model's own products, where a
    CPU's sums them in float64 and spreads a bias by a product (`dew.nn.precision`)."""
    if isinstance(graph, dict):
        return sum(jaxpr_products(part, state_mac=state_mac) for part in graph.values())
    if isinstance(graph, tuple | list):
        return sum(jaxpr_products(part, state_mac=state_mac) for part in graph)
    if not hasattr(graph, "eqns"):
        if hasattr(graph, "jaxpr"):
            return jaxpr_products(graph.jaxpr, state_mac=state_mac)
        return 0
    total, producers = 0, {}
    consumers = {}
    for equation in graph.eqns:
        for variable in equation.invars:
            if not isinstance(variable, jaxpr_core.Literal):
                consumers.setdefault(variable, []).append(equation)
    for equation in graph.eqns:
        primitive = equation.primitive.name
        if primitive == "scan":
            total += equation.params["length"] * jaxpr_products(equation.params["jaxpr"], state_mac=state_mac)
        elif primitive == "cond":
            total += max(jaxpr_products(branch, state_mac=state_mac) for branch in executed(equation))
        elif primitive == "dot_general":
            left = equation.invars[0].aval.shape
            contracted = equation.params["dimension_numbers"][0][0]
            terms = np.prod([left[axis] for axis in contracted], dtype=np.int64)
            factor = 2
            if np.issubdtype(equation.outvars[0].aval.dtype, np.complexfloating):
                factor = 8
                for operand in equation.invars:
                    if np.issubdtype(operand.aval.dtype, np.floating):
                        factor = 4
                    source = producer(producers, operand)
                    if source is not None and source.primitive.name == "convert_element_type" and (
                            np.issubdtype(source.invars[0].aval.dtype, np.floating)):
                        factor = 4  # Real input against complex weights.
                if all(user.primitive.name == "real" for user in consumers.get(equation.outvars[0], [])):
                    factor = 4  # Only the real component of a complex read is returned.
            total += factor * np.prod(equation.outvars[0].aval.shape, dtype=np.int64) * terms
        elif primitive in ("ragged_dot", "ragged_dot_general"):
            terms = equation.invars[0].aval.shape[-1]
            total += 2 * np.prod(equation.outvars[0].aval.shape, dtype=np.int64) * terms
        elif primitive == "conv_general_dilated":
            kernel = equation.invars[1].aval.shape
            dims = equation.params["dimension_numbers"].rhs_spec
            total += (2 * np.prod(equation.outvars[0].aval.shape, dtype=np.int64)
                      * np.prod([kernel[axis] for axis in dims[1:]], dtype=np.int64))
        elif state_mac and primitive == "reduce_sum":
            product = producer(producers, equation.invars[0])
            if product is not None and product.primitive.name == "mul":
                total += 2 * np.prod(product.outvars[0].aval.shape, dtype=np.int64)
        elif primitive == "mul" and convolution_tap(equation, producers):
            total += 2 * np.prod(equation.outvars[0].aval.shape, dtype=np.int64)
        elif state_mac and primitive == "mul":
            left, right = (spread_from(producers, var) for var in equation.invars)
            if (len(left) >= 2 and len(right) >= 2 and left[-1] == 1 and right[-2] == 1
                    and left[-2] > 1 and right[-1] > 1):
                total += 2 * np.prod(equation.outvars[0].aval.shape, dtype=np.int64)
        else:
            total += jaxpr_products(equation.params, state_mac=state_mac)
        for variable in equation.outvars:
            producers[variable] = equation
    return total


def spread_from(producers, variable) -> tuple[int, ...]:
    """`variable`'s shape before a spread over an axis by doubling concatenations of one value and a slice
    (Mamba's B and C over its channels, `dew.nn.mixers.mamba._spread`): an outer product's operand still,
    each element of the product one multiply."""
    walked, spread = variable, False
    source = producer(producers, walked)
    while source is not None and (source.primitive.name == "slice" or (
            source.primitive.name == "concatenate" and len(set(map(id, source.invars))) == 1)):
        spread = spread or source.primitive.name == "concatenate"
        walked = source.invars[0]
        source = producer(producers, walked)
    # A slice alone is no spread: only a walk that passed a concatenate of one value reads its source.
    return walked.aval.shape if spread else variable.aval.shape


def producer(producers, variable):
    """Scalar constants have no producer and Literal is intentionally unhashable."""
    return None if isinstance(variable, jaxpr_core.Literal) else producers.get(variable)


def convolution_tap(equation, producers):
    """The explicit depthwise conv's [D,K] column times a window of the
    activations shifted along time, [B,T,D] (the time-major layout) or [B,D,T].

    Dew avoids conv_general_dilated for this op; the two slices still expose
    its tap geometry independently of the model's declared kernel size. A
    tap's weights reach the product through Dew's one broadcast
    (`short_conv.spread_taps`, `precision.broadcast_summed`), whose spread a
    platform chooses (`precision.spread`: a CPU's products by ones, an
    accelerator's broadcast): the walk reads the value the choice spreads.
    """
    if len(equation.outvars[0].aval.shape) != 3:
        return False
    tapped = shifted = False
    for variable in equation.invars:
        if isinstance(variable, jaxpr_core.Literal):
            continue
        source = producer(producers, variable)
        while source is not None and (source.primitive.name in (
                "broadcast_in_dim", "convert_element_type", "squeeze", "reshape") or platform_choice(source)):
            source = producer(producers, source.invars[1] if platform_choice(source) else source.invars[0])
        if source is not None and source.primitive.name == "slice":
            original, selected = source.invars[0].aval.shape, source.outvars[0].aval.shape
            if len(original) == 2 and original[1] > 1 and selected == (original[0], 1):
                tapped = True
            narrowed = [axis for axis in range(len(original)) if original[axis] != selected[axis]]
            if len(original) == 3 and len(narrowed) == 1 and narrowed[0] in (1, 2):
                shifted = True
    return tapped and shifted


def platform_choice(equation) -> bool:
    """Whether `equation` is a platform's choice of one value's computation (`jax.lax.platform_dependent`, a
    `cond` over the platform's branches), its operand after the platform's index the value each branch
    computes from."""
    return equation.primitive.name == "cond" and equation.params.get("branches_platforms") is not None


@pytest.mark.parametrize("kind", ["gdn", "kda", "ssd", "mamba"])
def test_recurrent_state_macs_are_algorithm_independent_and_scan_aware(kind):
    """The model's three delta MACs (the prediction, the write and the readout of the updated state,
    `delta_flops`) and two SSD/Mamba MACs (`ssd_flops`), once per real token; the delta rule's and the SSD's
    token path executes one more, the hardware's alone (`written_read`), Mamba's selective scan none."""
    batch, length, heads, key, value = 2, 7, 2, 3, 5
    q = jnp.ones((batch, length, heads, key))
    v = jnp.ones((batch, length, heads, value))
    beta = jnp.ones((batch, length, heads))
    if kind in ("gdn", "kda"):
        g = jnp.zeros((batch, length, heads, key) if kind == "kda" else (batch, length, heads))
        rule = recurrent_delta_rule if kind == "kda" else recurrent_gated_delta_rule
        counted = forward_products(rule, q, q, v, g, beta, state_mac=True)
        tokens = batch * length
        assert delta_flops(np.full(batch, length), heads, key, value) == 6 * tokens * heads * key * value
        assert counted == 8 * tokens * heads * key * value
    elif kind == "ssd":
        b = jnp.ones((batch, length, heads, key))
        counted = forward_products(recurrent_ssd, v, beta, jnp.ones((heads,)), b, b,
                                    jnp.ones((heads,)), state_mac=True)
        tokens = batch * length
        assert ssd_flops(np.full(batch, length), heads, key, value) == 4 * tokens * heads * key * value
        assert counted == 6 * tokens * heads * key * value
    else:
        channels = 5
        x = jnp.ones((batch, length, channels))
        b = jnp.ones((batch, length, key))
        def rule(x, dt, a, b, c, d):
            return selective_scan(x, dt, a, b, c, d, chunk_size=1)
        counted = forward_products(rule, x, x, jnp.ones((channels, key)), b, b,
                                    jnp.ones((channels,)), state_mac=True)
        assert counted == 4 * batch * length * channels * key


@attending("reference")
@pytest.mark.parametrize("model", [
    GatedDeltaNet(8, 2, 2, 4, 3), KimiDeltaAttention(8, 2, 4), Mamba(8, 16, state_size=3, chunk_size=1),
    Mamba2(8, 2, 4, state_size=3, chunk_size=1),
    MultiHeadLatentAttention(8, 2, 16, 4, 3, 2, 2, 3, causal=False),
])
def test_remaining_recurrent_and_latent_modules_match_token_paths(model):
    """One-token recurrence has no chunk-prep products, and the convs
    compute no outputs over their zero history: the model's count is the
    full traced product count, with no tolerance to hide a missing learned
    projection. A delta rule's token reads its updated state (`recurrence.update`, rows 1859 and 1962),
    the analytic rule's three state products (`delta_flops`), and its token path the hardware's fourth
    (`written_read`)."""
    x, lengths = jnp.ones((2, 1, 8)), np.array([1, 1])
    variables = model.init(jax.random.key(202), x)
    executed = forward_products(model.apply, variables, x, state_mac=True)
    assert model.model_flops(lengths) + written_read(model, lengths) == executed


def written_read(model, lengths) -> float:
    """A delta rule's token path's read of its write apart from the state it updates (`recurrence.update`
    reads `(g q)^T S + q^T ((beta k) c^T)` as the chunked form does), one product past the model's three
    (`delta_flops`): the hardware's work alone, as the fused attention backward's recomputed `Q K^T` is (row
    3948); the SSD's write read apart as well, one past its two (`ssd_flops`); none for another module."""
    if isinstance(model, Mamba2):
        return ssd_flops(lengths, model.num_heads, model.state_size, model.head_dim) / 2
    if isinstance(model, GatedDeltaNet):
        return delta_flops(lengths, model.num_v_heads, model.head_k_dim, model.head_v_dim) / 3
    if isinstance(model, KimiDeltaAttention):
        return delta_flops(lengths, model.num_heads, model.head_dim, model.head_dim) / 3
    return 0.0


@attending("reference")
@pytest.mark.parametrize("kind", ["laya", "joint"])
def test_decision_heads_match_every_forward_product_including_pooling(kind):
    states = jnp.ones((1, 4, 8))
    inputs = DecisionInputs(tokens=jnp.ones((1, 4), jnp.int32), segments=jnp.ones((1, 4), jnp.int32),
        kinds=jnp.zeros((1, 1), jnp.int32), questions=jnp.ones((1, 1), bool),
        spans=jnp.array([[[0, 2]]]), option_spans=jnp.array([[[[2, 3], [3, 4]]]]),
        options=jnp.ones((1, 1, 2), bool))
    model = (DecisionHead(8, layers=1) if kind == "laya" else
             JointSchemaHead(8, width=8, heads=2, layers=1, routing_layers=1, feedforward=16))
    table = jnp.ones((16, 8)) if kind == "joint" else None
    variables = model.init(jax.random.key(205), states, inputs, table)
    count = model.decision_flops(np.array([4]), np.array([1]), np.array([2]))
    # The joint head writes its two cosines (`dew.nn.norms.cosine`), its fields' against its options' and
    # its prior's lexical against its anchors', as multiply+reduce, not dot_general: each 2 * 8 FLOPs a slot,
    # over its 2 option slots.
    scalar_cosine = 2 * (2 * 8 * 2) if kind == "joint" else 0
    assert count == forward_products(model.apply, variables, states, inputs, table) + scalar_cosine


def test_a_residual_read_loops_counted_work_moves_with_its_streams_as_its_program_does():
    """A residual-read loop beside hyper-connections over the whole stack runs each read on every stream
    (`pass_rules.over_streams`): between two streams and four, its counted work moves as its traced
    program's products do (`traced_flops`) and by each read's scores beside them, which it forms entrywise
    (a source's sum of its products with the query, no product a trace counts): a score a source a layer, as
    wide as the stream, each later evaluation, each stream."""
    from model_support import TINY_DECODER

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.flops import traced_flops
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.pass_rules import ResidualReads, TimeReads

    ids, lengths = jnp.ones((2, 8), jnp.int32), np.array([8, 8])
    reads, steps = ResidualReads(1, TimeReads(3)), 3

    def work(streams: int) -> tuple[float, float]:
        model = CausalTransformer(vocab_size=37, **TINY_DECODER,
                                  hyper_connections=HyperConnections(hc_mult=streams, head="weighted"),
                                  loop=Loop(steps, step_norm=False, rule=reads))
        variables = jax.eval_shape(model.init, jax.random.key(0), ids)
        return model.model_flops(lengths), traced_flops(model.apply, variables, ids)

    (counted_two, traced_two), (counted_four, traced_four) = work(2), work(4)
    span = (0, TINY_DECODER["num_layers"])
    scores = 2 * lengths.sum() * TINY_DECODER["emb_features"] * sum(
        reads.sources(span, layer) for layer in range(*span)) * (steps - 1) * (4 - 2)
    assert counted_four - counted_two == traced_four - traced_two + scores


@pytest.mark.parametrize("exit_at", ["block", "coda"])
def test_a_looped_decoders_stream_head_is_counted_at_every_collapse_of_its_streams(exit_at):
    """A residual-read loop under an exit gate collapses its streams for the head, for its last pass's gate
    and, for each earlier pass, for its exit and, where the gate reads the block, for its gate apart: its
    learned stream head (`head='weighted'`) counted at each collapse beside one that learns none."""
    from model_support import TINY_DECODER

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.hyper_connections import HyperConnections, stream_head
    from dew.nn.pass_rules import ResidualReads, TimeReads

    lengths, steps = np.array([8, 8]), 3
    loop = Loop(steps, step_norm=False, rule=ResidualReads(1, TimeReads(3)), exit_gate=True, exit_at=exit_at)

    def model(streams: HyperConnections) -> CausalTransformer:
        return CausalTransformer(vocab_size=37, **TINY_DECODER, hyper_connections=streams, loop=loop)

    weighted = HyperConnections(hc_mult=2, head="weighted")
    learned = model(weighted)
    collapses = 1 + 1 + (steps - 1) * (2 if exit_at == "block" else 1)
    head = stream_head(weighted, learned.emb_features, learned.norm_eps, parent=None).model_flops(lengths)
    plain = model(HyperConnections(hc_mult=2, head="mean"))
    assert learned.model_flops(lengths) - plain.model_flops(lengths) == collapses * head


def _rime_work_cases() -> list[tuple]:
    """Representative composite `(work_rule, decomp, abstract_operands, attrs, bounded)` cases for O(1)
    analytic `WorkRule` parity verification."""
    import jax.numpy as jnp

    import dew._rime.composites.attention as att_c
    import dew._rime.composites.common as cc
    import dew._rime.composites.recurrence as rec_c
    import dew._rime.composites.rows as rows_c
    import dew._rime.composites.walks as walks_c
    from dew._rime.composites.gemm import (
        _batched_gemm_decomp,
        _batched_gemm_work,
        _gemm_decomp,
        _gemm_work,
        _grouped_gmm_decomp,
        _grouped_gmm_work,
        _grouped_tgmm_decomp,
        _grouped_tgmm_work,
        _linear_ce_decomp,
        _linear_ce_merge_decomp,
        _merge_gemv,
        _pair_nk_work,
        _splitk_gemv_decomp,
        _syrk_decomp,
        _syrk_work,
        _whole_tgmm_work,
    )

    s = jax.ShapeDtypeStruct
    bf16, f32, i32, u8 = jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint8
    return [
        (_gemm_work, _gemm_decomp, (s((32, 64), bf16), s((48, 64), bf16)),
         {"epilogue": "plain", "scale_mode": "none", "accumulate": False, "uses_pdl": False,
          "accurate": False}, False),
        (_gemm_work, _gemm_decomp,
         (s((32, 64), bf16), s((64, 48), bf16), s((64, 48), bf16)),
         {"epilogue": "swiglu", "scale_mode": "none", "accumulate": False, "uses_pdl": False,
          "accurate": False, "b_layout": "kn", "b_parts": 2}, False),
        (_gemm_work, _gemm_decomp,
         (s((32, 32), u8), s((64, 32), u8), s((32, 4), u8), s((64, 4), u8)),
         {"epilogue": "plain", "scale_mode": "block_scaled_nvfp4", "accumulate": False,
          "uses_pdl": False, "accurate": False}, False),
        (_grouped_gmm_work, _grouped_gmm_decomp,
         (s((32, 64), bf16), s((4, 48, 64), bf16), s((4, 48, 64), bf16), s((5,), i32), s((40,), i32)),
         {"epilogue": "swiglu", "scale_mode": "none", "gather_mode": "gathered_rows",
          "accumulate": False, "uses_pdl": False, "accurate": False, "b_parts": 2}, True),
        (_batched_gemm_work, _batched_gemm_decomp,
         (s((3, 16, 64), bf16), s((3, 32, 64), bf16)), {"uses_pdl": False, "accurate": False}, False),
        (_whole_tgmm_work, _grouped_tgmm_decomp,
         (s((32, 48), bf16), s((40, 64), bf16), s((2,), i32), s((40,), i32)),
         {"scale_mode": "none", "gather_mode": "gathered_rows", "accumulate": False,
          "uses_pdl": False, "accurate": False}, False),
        (_grouped_tgmm_work, _grouped_tgmm_decomp,
         (s((48, 32), u8), s((64, 32), u8), s((5,), i32), s((48, 4), u8), s((64, 4), u8)),
         {"scale_mode": "block_scaled_nvfp4", "gather_mode": "none", "accumulate": False,
          "uses_pdl": False, "accurate": False}, True),
        (_pair_nk_work, _splitk_gemv_decomp, (s((4, 64), bf16), s((48, 64), bf16)),
         {"epilogue": "plain", "routed": False, "accumulate": False, "requested_splits": 1,
          "uses_pdl": False, "accurate": False}, False),
        (cc.zero_work, _merge_gemv, (s((4, 2, 48), f32),),
         {"output_dtype": "bf16", "io_dtype": "bf16", "accurate": False}, False),
        (_syrk_work, _syrk_decomp, (s((32, 64), bf16),), {"uses_pdl": False}, False),
        (_pair_nk_work, _linear_ce_decomp,
         (s((16, 64), bf16), s((128, 64), bf16), s((16,), i32)),
         {"has_bias": False, "round_logits": False, "emit_best": False, "accurate": False,
          "uses_pdl": False, "requested_tile_n": 64}, False),
        (cc.zero_work, _linear_ce_merge_decomp,
         (s((2, 16), f32), s((2, 16), f32), s((2, 16), f32), s((2, 16), f32), s((16,), i32)),
         {"vocab_size": 128, "emit_best": False, "accurate": False, "uses_pdl": False}, False),
        (cc.zero_work, rows_c._row_norm_fwd_of(jnp.dtype(bf16)), (s((16, 64), bf16), s((64,), bf16)),
         {"kind": "rmsnorm", "residual": "none", "gate_form": "none", "gate_activation": "silu",
          "has_weight": True, "has_bias": False, "weight_offset": False, "after_cast": False,
          "inverse_rounded": False, "weight_first": False, "weight_period": 1,
          "inject_group_size": 1, "accurate": False, "uses_pdl": False, "eps": 1e-6}, False),
        (rows_c._mhc_collapsed_norm_work, rows_c._collapsed_of(jnp.dtype(bf16), None),
         (s((16, 256), bf16), s((16, 4), f32), s((64,), bf16)),
         {"streams": 4, "backward": False, "has_weight": True, "weight_offset": False,
          "after_cast": False, "has_read_cotangent": False, "weight_first": False,
          "inverse_rounded": False, "eps": 1e-6, "accurate": False, "uses_pdl": False}, False),
        (rows_c._mhc_collapsed_norm_work, rows_c._collapsed_of(jnp.dtype(bf16), 1),
         (s((16, 256), bf16), s((16, 4), f32), s((16, 64), bf16), s((16,), f32), s((64,), bf16)),
         {"streams": 4, "backward": True, "has_weight": True, "weight_offset": False,
          "after_cast": False, "has_read_cotangent": False, "weight_first": False,
          "inverse_rounded": False, "eps": 1e-6, "accurate": False, "uses_pdl": False}, False),
        (rows_c._mhc_stream_mix_work, rows_c._stream_mix_of(None),
         (s((16, 256), bf16), s((16, 16), f32), s((16, 4), f32), s((16, 64), bf16)),
         {"kind": "mhc_residual_mix", "streams": 4, "backward": False, "uses_pdl": False}, False),
        (rows_c._indexer_scores_work(32), rows_c._indexer_scores_of(32),
         (s((2, 8, 4, 16), bf16), s((2, 32, 16), bf16)),
         {"scale": 0.25, "uses_pdl": False}, False),
        (cc.zero_work, rec_c._conv_fwd_of(((16, 0, "bfloat16"),)),
         (s((2, 8, 16), bf16), s((16, 4), bf16)),
         {"has_bias": False, "has_silu": True, "has_state_in": False, "has_state_out": False,
          "accurate": False, "uses_pdl": False}, False),
        (cc.zero_work, rec_c._conv_bwd_of(((16, 0, "bfloat16"),)),
         (s((2, 8, 16), bf16), s((16, 4), bf16), s((2, 8, 16), bf16)),
         {"has_bias": False, "has_silu": True, "has_state_in": False, "has_state_out": False,
          "accurate": False, "uses_pdl": False}, False),
        (cc.zero_work, walks_c._diagonal_scan_decomp,
         (s((2, 8, 16), bf16), s((2, 8, 16), f32), s((2, 16), f32)), {"span_tokens": 4}, False),
        (cc.zero_work, att_c._merge_of(jnp.dtype(bf16)),
         (s((4, 2, 2, 16), f32), s((4, 2, 2), f32)), {}, False),
    ]


def test_analytic_rime_composite_work_rules_match_traced_flops():
    """Every O(1) analytic composite `WorkRule` matches `traced_flops` (`products_work`) exactly without
    invoking a CPU `jax.make_jaxpr` trace during `_work_of`."""
    import jax.numpy as jnp

    import dew._rime.composites.common as cc
    import dew._rime.composites.recurrence as rec_c
    from dew._rime.composites.gemm import _grouped_gmm_decomp, _grouped_tgmm_decomp

    s, i32 = jax.ShapeDtypeStruct, jnp.int32
    conv_bwd = rec_c._conv_bwd_of(((16, 0, "bfloat16"),))
    for rule, decomp, ops, attrs, bounded in _rime_work_cases():
        assert rule is not cc.products_work and rule is not cc.bounded_products_work
        got_w = rule(decomp, ops, **attrs)
        if attrs.get("gather_mode") == "gathered_rows":
            # `rows_taken` lowers through `empty2`, which `traced_flops` leaves unsized; analytic rules count
            # the exact gathered product `2 * M_gathered * N * K`.
            expected_flops = float(2 * 40 * (96 if decomp is _grouped_gmm_decomp else 48) * 64)
            assert got_w == cc.Work(expected_flops, expected_flops, bounded=bounded), (decomp, got_w)
        elif rule is cc.zero_work and decomp is conv_bwd:
            # `jax.vjp(xla_conv1d)` also lowers through `empty2`; `zero_work` sizes `depthwise_conv1d_bwd`.
            assert got_w == cc.ZERO_WORK, (decomp, got_w)
        else:
            ref_ops = (ops[0], ops[1], s((2,), i32), *ops[3:]) if decomp is _grouped_tgmm_decomp else ops
            expected_w = (cc.bounded_products_work if bounded else cc.products_work)(decomp, ref_ops, **attrs)
            assert got_w == expected_w, (decomp, got_w, expected_w)
        clean_entries = tuple((k, type(v), v) for k, v in sorted(attrs.items()))
        assert cc._work_of(rule, decomp, clean_entries, ops)


def test_public_rime_composite_emitters_account_work_without_tracing_decompositions():
    """Representative public Rime composite emitters record exact `model_flops` / `flops` via their wired
    analytic `WorkRule` without triggering `products_work` decomposition traces (row 21638)."""
    import jax.numpy as jnp

    import dew._rime.composites.common as cc
    from dew._rime.composites.attention import attention_decode_merge
    from dew._rime.composites.gemm import gemm, grouped_gmm, grouped_tgmm, linear_ce, syrk
    from dew._rime.composites.recurrence import depthwise_conv1d_fwd
    from dew._rime.composites.rows import indexer_scores, mhc_collapsed_norm, mhc_stream_mix, row_norm_fwd
    from dew._rime.composites.walks import diagonal_scan
    from dew._rime.rows_dispatch import ChannelWalk
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    s, bf16, f32, i32 = jax.ShapeDtypeStruct, jnp.bfloat16, jnp.float32, jnp.int32
    with generation.assumed("sm103"):
        diag_span = ChannelWalk(sm="sm_103a", shape=(2, 16, 64), io_dtype="bf16",
                                gate_dtype="f32", starts=False).span()
    emits = [
        ("gemm", lambda a, b: gemm(a, b),
         (s((64, 64), bf16), s((96, 64), bf16)), float(2 * 64 * 96 * 64)),
        ("grouped_gmm", lambda a, w, o: grouped_gmm(a, w, o),
         (s((64, 64), bf16), s((2, 96, 64), bf16), s((3,), i32)), float(2 * 64 * 96 * 64)),
        ("grouped_tgmm", lambda a, b, o: grouped_tgmm(a, b, o),
         (s((64, 48), bf16), s((64, 64), bf16), s((3,), i32)), float(2 * 64 * 48 * 64)),
        ("syrk", lambda a: syrk(a), (s((64, 64), bf16),), float(2 * 64 * 64 * 64)),
        ("linear_ce", lambda x, w, t: linear_ce(x, w, t),
         (s((64, 64), bf16), s((128, 64), bf16), s((64,), i32)), float(2 * 64 * 128 * 64)),
        ("row_norm_fwd", lambda x, w: row_norm_fwd(x, weight=w),
         (s((64, 64), bf16), s((64,), bf16)), 0.0),
        ("mhc_collapsed_norm", lambda x, p, w: mhc_collapsed_norm(x, p, w, streams=4, has_weight=True),
         (s((64, 256), bf16), s((64, 4), f32), s((64,), bf16)), float(2 * 64 * 4 * 64)),
        ("mhc_stream_mix", lambda x, h, post, y: mhc_stream_mix(x, h, post, y, streams=4),
         (s((64, 256), bf16), s((64, 16), f32), s((64, 4), f32), s((64, 64), bf16)),
         float(2 * 64 * 16 * 64)),
        ("indexer_scores", lambda q, k: indexer_scores(q, k, 0.25),
         (s((2, 8, 4, 64), bf16), s((2, 32, 64), bf16)), float(2 * 2 * 8 * 4 * 32 * 64)),
        ("depthwise_conv1d_fwd", lambda x, w: depthwise_conv1d_fwd(x, w, has_silu=True),
         (s((2, 16, 64), bf16), s((64, 4), bf16)), 0.0),
        ("diagonal_scan", lambda x, g, st: diagonal_scan(x, g, st, span_tokens=diag_span),
         (s((2, 16, 64), bf16), s((2, 16, 64), f32), s((2, 64), f32)), 0.0),
        ("attention_decode_merge",
         lambda o, lse: attention_decode_merge(o, lse, out_dtype=jnp.dtype(bf16)),
         (s((4, 2, 2, 64), f32), s((4, 2, 2), f32)), 0.0),
    ]
    cc._work_of.cache_clear()
    traced_events: list[str] = []

    def _on_event(event: str, **_) -> None:
        if event == "/dew/composite/products_work":
            traced_events.append(event)

    jax.monitoring.register_event_listener(_on_event)
    try:
        with generation.assumed("sm103"):
            for label, fn, shapes, expected in emits:
                calls = [c for c in kernel_calls(jax.jit(fn).lower(*shapes), unrun=True) if c.kind == "rime"]
                assert len(calls) == 1, (label, calls)
                assert calls[0].flops == expected and calls[0].model_flops == expected, (
                    label, expected, calls[0])
    finally:
        jax.monitoring.unregister_event_listener(_on_event)
    assert not traced_events, traced_events

