"""GRPO over packed rows against GRPO over one unmerged row per model call.

A multi-call rollout whose history stays append-only merges into one chain,
and several chains share a row. Each sampled id must still be scored with
exactly the prefix its call saw, so the packed loss, its gradient and its
proximal log-probabilities equal the ones computed call by call.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import float64_held
from model_support import attending
from reference_error import assert_as_exact, assert_rows_near, dew_path

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.base import Step
from dew.objectives.rl import GRPOObjective
from dew.objectives.rl.sessions import (
    ADVANTAGES_KEY,
    BEHAVIOR_LOG_PROBS_KEY,
    IDS_KEY,
    OLD_LOG_PROBS_KEY,
    POSITIONS_KEY,
    RESPONSE_MASK_KEY,
    SEGMENT_IDS_KEY,
    Call,
    Session,
    Status,
    advantages,
    pack,
)

VOCAB = 16
WIDTH = 24


def _model(dtype="float32"):
    """The policy the tests run on the xla kernel (`attending`), its float64 twin on the reference path, as
    every float64 attention is."""
    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2,
                             mlp_features=32, max_seq_len=64, dtype=dtype)


def _rollouts(samples: int = 4):
    rng = np.random.default_rng(0)

    def ids(count):
        return tuple(int(value) for value in rng.integers(1, VOCAB, count))

    def logps(count):
        return tuple(float(value) for value in -rng.random(count))

    rollouts = []
    for sample in range(samples):
        first = Call(ids(3), ids(2), logps(2), "tool_calls", 0)
        # Append-only: the second prompt holds the first call's prompt and sampled ids.
        second = Call(first.prompt + first.tokens + ids(2), ids(3), logps(3), "tool_calls", 0)
        # A rewrite: the third call's history drops the second call's sampled ids.
        third = Call(second.prompt + ids(1), ids(2), logps(2), "stop", 0)
        rollouts.append(Session("t", str(sample // 2), sample, 0, (first, second, third),
                                Status.COMPLETED, float(sample % 2)))
    return rollouts


def _per_call(rollouts):
    """One chain per row, one row per call: the unmerged layout, each call's
    prompt then its sampled ids, carrying its rollout's advantage."""
    values = advantages(rollouts)
    calls = [(call, values[index][number]) for index, rollout in enumerate(rollouts)
             for number, call in enumerate(rollout.calls)]
    shape = (len(calls), WIDTH)
    ids, segments, positions = np.zeros(shape, np.int32), np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    mask, behavior, advantage = (
        np.zeros(shape, np.float32),
        np.zeros(shape, np.float32),
        np.zeros(shape, np.float32),
    )
    for row, (call, value) in enumerate(calls):
        size, count = len(call.prompt), len(call.tokens)
        ids[row, :size + count] = (*call.prompt, *call.tokens)
        segments[row, :size + count] = 1
        positions[row, :size + count] = np.arange(size + count)
        mask[row, size:size + count] = 1
        behavior[row, size:size + count] = call.behavior_log_probs
        advantage[row, :size + count] = value
    return {IDS_KEY: ids, SEGMENT_IDS_KEY: segments, POSITIONS_KEY: positions, RESPONSE_MASK_KEY: mask,
            OLD_LOG_PROBS_KEY: behavior, BEHAVIOR_LOG_PROBS_KEY: behavior, ADVANTAGES_KEY: advantage}


def _loss(objective, params, batch, reference):
    step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=reference)
    return objective.loss(params, batch, step)[0].mean()[0]


def _step(objective, params, batch, reference):
    """The loss and its gradient."""
    value, gradients = jax.value_and_grad(lambda p: _loss(objective, p, batch, reference))(params)
    return {"loss": value, "gradients": gradients}


PACKED_SEEDS = 32
"""Check 1's declared seeds for the packed step against the per-call step, sized by `seeds_for` paired
over `PACKED_SAMPLES` rollouts (16 at ppo, 32 at cispo): the two arms run one model over the same calls,
so they share their upstream rounding."""

PACKED_SAMPLES = 16
"""The rollouts the packed step's check 1 reads: a norm's scale gradient sums its few entries over every
position, and over four rollouts' the two arms' sums, rounded apart where XLA:CPU's fusions block them
(row 4523), spread their error ratios past what 640 seeds resolve; over sixteen both decide."""


@attending("xla")
@pytest.mark.parametrize("policy_loss", ["ppo", "cispo"])
def test_packed_grpo_computes_per_call_grpo_on_the_unmerged_chains(policy_loss):
    """Packing preserves the per-call loss and gradients: the fp32 objective over the packed rows is on
    par with it over one row a call (check 1), each drawn policy and its reference 0.9 of it, the truth
    the per-call step in float64. Everything runs on CPU, since a TPU has no float64."""
    rollouts = _rollouts(PACKED_SAMPLES)
    packed = pack(rollouts, WIDTH)
    assert packed[IDS_KEY].shape[0] < sum(len(rollout.calls) for rollout in rollouts)
    assert packed[SEGMENT_IDS_KEY].max() >= 2, "rows share chains"
    packed[OLD_LOG_PROBS_KEY] = packed[BEHAVIOR_LOG_PROBS_KEY]
    unmerged = _per_call(rollouts)
    objective = GRPOObjective(_model(), WIDTH - 1, beta=0.1, policy_loss=policy_loss)
    twin = GRPOObjective(_model(jnp.float64), WIDTH - 1, beta=0.1,
                         policy_loss=policy_loss)

    # One compiled initializer: an eager one compiles every initializer op anew for each seed.
    initialize = jax.jit(objective.init)

    def draw(seed):
        params = initialize(jax.random.key(seed))
        return params, jax.tree.map(lambda leaf: leaf * 0.9, params)

    def truth(params, reference):
        return _step(twin, params, float64_held(unmerged), reference)

    with jax.default_device(jax.devices("cpu")[0]):
        assert_as_exact(lambda params, reference: _step(objective, params, packed, reference),
                        dew_path(lambda params, reference: _step(objective, params, unmerged, reference)),
                        draw, f"packed {policy_loss}", seeds=PACKED_SEEDS, truth_fn=truth)


@attending("xla")
def test_a_split_steps_mismatch_diagnostics_pool_into_the_whole_batchs():
    """The importance diagnostics of rows read in two parts, each part's statistics joined as a split step
    joins its microbatches' (`Pooled.pooled`), are the whole batch's: the effective sample size, which no
    mean of the parts' sizes is, from its summed weights, squares and tokens (`EffectiveSize`), and the
    token means each weighed by its part's tokens. The parts hold the batch's tokens unevenly."""
    from dew.objectives.base import Pooled

    packed = pack(_rollouts(), WIDTH)
    model = _model()
    params = GRPOObjective(model, WIDTH - 1).init(jax.random.key(3))
    behaved = GRPOObjective(model, WIDTH - 1, behavior_importance=(0.5, 5.0))
    packed[OLD_LOG_PROBS_KEY] = np.asarray(behaved.packed_log_probs(params, packed))
    # Behavior likelihoods off the proximal ones by a row's own amount, so the weights vary.
    packed[BEHAVIOR_LOG_PROBS_KEY] = np.asarray(packed[OLD_LOG_PROBS_KEY]) - 0.3 * np.arange(
        len(packed[OLD_LOG_PROBS_KEY]))[:, None] * np.asarray(packed[RESPONSE_MASK_KEY])
    step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=None)
    rows = len(packed[OLD_LOG_PROBS_KEY])
    parts = [{name: np.asarray(column)[cut] for name, column in packed.items()}
             for cut in (slice(0, 1), slice(1, rows))]
    whole = behaved.loss(params, packed, step)[1]
    joined = [behaved.loss(params, part, step)[1] for part in parts]
    tokens = [float(np.asarray(part[RESPONSE_MASK_KEY]).sum()) for part in parts]
    assert tokens[0] != tokens[1]
    for key in ("mismatch/ess", "mismatch/kl", "mismatch/k3_kl", "masked/band"):
        pooled = Pooled.pooled([aux.pooled[key] for aux in joined]).mean()[0]
        assert_rows_near(np.atleast_1d(pooled), np.atleast_1d(whole.metrics[key]), key, scaled=1e-5)
    assert len({round(float(aux.metrics["mismatch/ess"]), 4) for aux in (whole, *joined)}) == 3


@attending("xla")
def test_mismatch_metrics_describe_every_trainable_token_whatever_a_mask_rejects():
    """verl computes IS weights and off-policy metrics over the response mask
    and applies rejection to the loss alone: a masked loss's metrics are the
    open loss's, bit for bit, the same terms summed alike."""
    packed = pack(_rollouts(), WIDTH)
    model = _model()
    params = GRPOObjective(model, WIDTH - 1).init(jax.random.key(3))
    packed[OLD_LOG_PROBS_KEY] = np.asarray(GRPOObjective(model, WIDTH - 1).packed_log_probs(params, packed))
    step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=None)
    _, open_aux = GRPOObjective(model, WIDTH - 1, behavior_importance=(0.5, 5.0)).loss(params, packed, step)
    _, masked_aux = GRPOObjective(model, WIDTH - 1, behavior_importance=(0.5, 5.0),
                                  sequence_mask=(0.99, 1.01)).loss(params, packed, step)
    assert float(masked_aux.metrics["masked/sequence"]) == 1.0
    for key in ("mismatch/kl", "mismatch/k3_kl", "mismatch/ess", "masked/band"):
        assert float(masked_aux.metrics[key]) == float(open_aux.metrics[key]), key
    assert float(open_aux.metrics["mismatch/kl"]) > 0.1


