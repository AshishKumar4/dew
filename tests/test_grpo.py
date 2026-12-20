"""GRPO: the clipped-surrogate-plus-KL composition against verl.

The loss must match verl 0.9's PPO path with the GRPO settings
(`compute_policy_loss_vanilla` with `clip_ratio` 0.2 both sides,
`clip_ratio_c` 3.0 and `token-mean`, plus `beta` times the `token-mean` k3
from `kl_penalty_forward`). The reference is tests/fixtures/rl/grpo.npz,
recorded by tools/parity_grpo.py from torch over the seeds check 1 draws,
each a rollout: old, current and reference log-probabilities, both-signed
advantages, and a mask with short tails, with entries past every clip point.
`GRPOObjective` reads the same terms out of the rolled-out batch.
"""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import assert_as_exact, assert_rows_near, with_gradients
from rl_support import TinyHead, assert_filled_batch_invariants
from steady_state import steady_state

from dew.data.prompts import INFO_KEY, LENGTH_KEY, PROMPT_KEY, SOURCE_KEY, TRUTH_KEY, _utf8
from dew.objectives.rl import GRPOObjective, RolloutScheduler
from dew.objectives.rl.sessions import (
    ADVANTAGES_KEY,
    BEHAVIOR_LOG_PROBS_KEY,
    DISTILLED_SUPPORT_KEY,
    HEAD_IDS_KEY,
    HEAD_LOG_PROBS_KEY,
    IDS_KEY,
    OLD_LOG_PROBS_KEY,
    POSITIONS_KEY,
    RESPONSE_MASK_KEY,
    SEGMENT_IDS_KEY,
    TEACHER_LOG_PROBS_KEY,
)
from dew.sampling import Sampling
from dew.training import TrainerAdvanced

VOCAB = 8
PROMPT_WIDTH = 5
RESPONSE_WIDTH = 3
ROWS = 2


# --- the objective -------------------------------------------------------------

def rollout_batch(seed=0):
    """Two packed rows, one chain each, the last RESPONSE_WIDTH ids sampled,
    with a short second response."""
    rng = np.random.RandomState(seed)
    width = PROMPT_WIDTH + RESPONSE_WIDTH
    ids = rng.randint(0, VOCAB, (ROWS, width)).astype(np.int32)
    mask = np.zeros((ROWS, width), np.float32)
    mask[:, PROMPT_WIDTH:] = 1
    mask[1, -1] = 0
    terms = np.where(mask != 0, rng.normal(-0.5, 0.5, (ROWS, width)), 0).astype(np.float32)
    advantages = np.where(mask != 0, rng.normal(0, 1, (ROWS, width)), 0).astype(np.float32)
    return {
        IDS_KEY: jnp.asarray(ids),
        SEGMENT_IDS_KEY: jnp.ones((ROWS, width), jnp.int32),
        POSITIONS_KEY: jnp.tile(jnp.arange(width, dtype=jnp.int32), (ROWS, 1)),
        OLD_LOG_PROBS_KEY: jnp.asarray(terms),
        BEHAVIOR_LOG_PROBS_KEY: jnp.asarray(terms),
        ADVANTAGES_KEY: jnp.asarray(advantages),
        RESPONSE_MASK_KEY: jnp.asarray(mask),
    }


def test_a_rollout_run_drawing_its_pass_count_draws_each_batch_at_its_steps_count():
    """A GRPO run of a looped policy drawing its pass count (`TrainerAdvanced(sampled_passes=)`) through its
    RL scheduler draws each step's batch at the run's count at that step, every row of the batch at it
    (`LOOP_PASSES`), which its scoring and its step's microbatches read: the scheduler is handed the run's
    draw (`PhasePasses.draw`, `RolloutScheduler.draws_passes`) before the run's first step (row 17291); a
    later fit through the same scheduler that draws no count draws its batches at every pass (row 17291's
    review: the scheduler kept the earlier fit's draw). Each batch's sampled ids hold the likelihoods the
    policy scores them at its step's count, a scoring of its own handed that count, not those it scores at
    every pass where the count is fewer (row 17697: the count the scheduler stamped was read, never the one
    its draws ran at)."""
    import optax
    from model_support import TINY_DECODER

    from dew.batch import LOOP_PASSES
    from dew.data import Memory, prompts
    from dew.data.text import tokenizer_for
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.training import Layout, Trainer
    from dew.training.phase_passes import SampledPasses

    tokenizer = str(Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-chat")
    rows = [{"prompt": "hi", "data_source": "rule", "ground_truth": "a"}] * 8
    model = CausalTransformer(vocab_size=tokenizer_for(tokenizer).vocab_size,
                              **{**TINY_DECODER, "num_layers": 2}, dtype="float32",
                              loop=Loop(3, step_norm=False))
    objective = GRPOObjective(model, 8 + 4 - 1)
    drawn, scored = [], []

    class Recorded(RolloutScheduler):
        def __call__(self, state, batch, key, further=None, *, objective):
            packed = super().__call__(state, batch, key, further, objective=objective)
            counts = packed.get(LOOP_PASSES)
            drawn.append((int(state.step), None if counts is None else np.asarray(counts)))
            if counts is not None:
                # The draws' likelihoods beside the policy's at the count and at every pass, its sampled ids'.
                assert isinstance(objective, GRPOObjective)
                params = state.variables
                every = {key: value for key, value in packed.items() if key != LOOP_PASSES}
                response = np.asarray(packed[RESPONSE_MASK_KEY]) != 0
                scored.append((int(np.asarray(counts).flat[0]),
                               *(np.asarray(held, np.float32)[response] for held in (
                                   packed[BEHAVIOR_LOG_PROBS_KEY], objective.packed_log_probs(params, packed),
                                   objective.packed_log_probs(params, every)))))
            return packed

    sampled = SampledPasses(2.0, 0.5, 3)
    rollout = Recorded.sampled(objective, lambda text, record: float(len(text)), groups=2, max_new_tokens=4,
                               sampling=Sampling(temperature=1.0))
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), rollout=rollout,
                                               sampled_passes=sampled))
    data = Memory(rows).filter_map(prompts.encode(tokenizer, max_prompt_len=8)).batch(8)
    trainer.fit(data, steps=3)
    words = tuple(int(word) for word in np.asarray(jax.random.key_data(trainer.key)).ravel())
    assert [step for step, _ in drawn] == [0, 1, 2]
    for step, counts in drawn:
        assert counts is not None, step
        np.testing.assert_array_equal(counts, np.full(counts.shape, sampled.count(words, step)))
    assert len(scored) == 3 and any(count < 3 for count, *_ in scored), scored
    for count, recorded, counted, every in scored:
        assert_rows_near(recorded, counted, f"{count} passes' draws", scaled=1e-4)
        if count < 3:
            with pytest.raises(AssertionError):
                assert_rows_near(recorded, every, f"{count} passes' draws at every pass", scaled=1e-4)
    drawn.clear()
    fixed = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), rollout=rollout)
    Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), advanced=fixed).fit(data, steps=1)
    assert drawn == [(0, None)], drawn


def test_a_prompt_dataset_trains_as_the_prompt_config_does():
    """`Trainer.fit` compiles a Dataset with the objective's own stages.
    GRPO adds none, so one rollout step over `prompts.encode` rows moves the
    policy exactly as one over the same prompts through the prompts preset."""
    import optax
    from bank_support import identical

    from dew.data import Loading, Memory, presets, prompts
    from dew.data.compile import compile
    from dew.data.text import tokenizer_for
    from dew.training import Layout, Trainer

    tokenizer = str(Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-chat")
    vocab = tokenizer_for(tokenizer).vocab_size
    rows = [{"prompt": "hi", "data_source": "rule", "ground_truth": "a"}] * 8

    def trained(data):
        objective = GRPOObjective(TinyHead(vocab_size=vocab), 8 + 4 - 1)
        rollout = RolloutScheduler.sampled(objective, lambda text, record: float(len(text)), groups=2,
                                           max_new_tokens=4, sampling=Sampling(temperature=1.0))
        trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                                   rollout=rollout))
        return trainer.fit(data, steps=1).variables

    identical(trained(Memory(rows).filter_map(prompts.encode(tokenizer, max_prompt_len=8)).batch(8)),
              trained(compile(Memory(rows).pipe(presets.prompts, tokenizer, max_prompt_len=8, batch=8),
                              read="memory", loading=Loading(workers=0))))


def test_a_rollout_after_the_first_reuses_its_programs_and_reads_only_what_it_scores():
    """Sampling a group of the same prompt width again runs the programs the
    first rollout compiled, and the host reads the drawn rows and the group
    advantages by name and nothing else (`steady_state`). The prompts reach
    the device as each batch arrives, so only reads are held."""
    objective = GRPOObjective(TinyHead(vocab_size=VOCAB), PROMPT_WIDTH + RESPONSE_WIDTH - 1, beta=0.01)
    state = SimpleNamespace(variables=nn.unbox(objective.init(jax.random.key(0))), step=0, updates=0)
    rollout = RolloutScheduler.sampled(objective, lambda *args: float(len(args[0]) % 3), groups=2,
                                       max_new_tokens=RESPONSE_WIDTH, sampling=Sampling(temperature=1.0))
    info = len("other")
    def pad(text):
        return _utf8(text, info)

    def batch(offset):
        rows = np.arange(PROMPT_WIDTH, dtype=np.int32)[None] + np.arange(2)[:, None] + offset
        prompts = rows % (VOCAB - 1) + 1
        return {PROMPT_KEY: prompts, LENGTH_KEY: np.full(2, PROMPT_WIDTH, np.int32),
                SOURCE_KEY: np.stack([pad("rule"), pad("other")]), TRUTH_KEY: np.stack([pad("1"), pad("2")]),
                INFO_KEY: np.stack([pad(""), pad("")])}

    keys = [jax.random.key(index) for index in range(3)]
    rollout(state, batch(0), keys[0], objective=objective)
    with steady_state(allow=("host_to_device",)):
        rolled = [rollout(state, batch(offset), key, objective=objective)
                  for offset, key in zip((1, 2), keys[1:], strict=True)]
    assert all(rows[IDS_KEY].shape == (4, PROMPT_WIDTH + RESPONSE_WIDTH) for rows in rolled)


def test_a_filled_prompt_batchs_repeats_are_neither_admitted_nor_trained_on():
    """A prompt batch a stream filled out with repeats of its own rows (`FilledBatch`, its last partial
    batch: `VALID_ROWS` marks the real ones) rolls out and admits a group of each real row alone, where the
    repeats' groups were admitted and trained on too (row 4408): the scheduler's record counts the real
    rows' groups, the packed rows hold their responses alone, and a batch of no real row admits none and
    packs no response."""
    from dew.batch import VALID_ROWS

    objective = GRPOObjective(TinyHead(vocab_size=VOCAB), PROMPT_WIDTH + RESPONSE_WIDTH - 1, beta=0.01)
    state = SimpleNamespace(variables=nn.unbox(objective.init(jax.random.key(0))), step=0, updates=0)
    records = []
    rollout = RolloutScheduler.sampled(objective, lambda *args: float(len(args[0]) % 3), groups=2,
                                       max_new_tokens=RESPONSE_WIDTH, sampling=Sampling(temperature=1.0),
                                       log=records.append)
    info = len("other")
    prompts = (np.arange(PROMPT_WIDTH, dtype=np.int32)[None] + np.arange(2)[:, None]) % (VOCAB - 1) + 1
    filled = np.asarray([0, 1, 0, 1])
    batch = {PROMPT_KEY: prompts[filled], LENGTH_KEY: np.full(4, PROMPT_WIDTH, np.int32),
             SOURCE_KEY: np.stack([_utf8("rule", info)] * 4), TRUTH_KEY: np.stack([_utf8("1", info)] * 4),
             INFO_KEY: np.stack([_utf8("", info)] * 4)}
    real = np.asarray([True, True, False, False])
    rolled = rollout(state, {**batch, VALID_ROWS: real}, jax.random.key(1), objective=objective)
    whole = rollout(state, batch, jax.random.key(1), objective=objective)
    assert [record.groups for record in records] == [2, 4]
    responses = [int(np.asarray(rows[RESPONSE_MASK_KEY]).any(axis=1).sum()) for rows in (rolled, whole)]
    assert responses == [2 * 2, 4 * 2]
    none = rollout(state, {**batch, VALID_ROWS: np.zeros(4, bool)}, jax.random.key(2), objective=objective)
    assert records[-1].groups == 0 and not np.asarray(none[RESPONSE_MASK_KEY]).any()
    from dew.data.dataset import FilledBatch

    packed = {key: np.concatenate([np.asarray(value), np.asarray(rollout_batch(2)[key])[:1]])
              for key, value in rollout_batch(0).items()}
    filled_packed = FilledBatch(4).map(packed)
    corrupted = {key: np.asarray(value).copy() for key, value in filled_packed.items()}
    corrupted[ADVANTAGES_KEY][3] = np.nan
    corrupted[OLD_LOG_PROBS_KEY][3] = np.nan
    corrupted[BEHAVIOR_LOG_PROBS_KEY][3] = np.nan
    assert_filled_batch_invariants(objective, filled_packed, corrupted,
                                   FilledBatch(4, real=False).map(packed))


def test_a_synchronous_collection_rescores_a_ratio_read_at_another_temperature():
    """A synchronous collection's raw likelihoods are the sampler's, the policy at temperature 1: a GRPO
    objective reading its ratio at another `sampling_temperature` has its packed rows rescored under the
    step's weights at the progress its loss reads (`Synchronous`'s `rescoring`), so each step's proximal
    column is the policy its loss scores, a ratio of 1 over unchanged weights; one at 1.0 keeps the raw
    likelihoods and runs no rescoring forward."""
    import optax

    from dew.data import Memory, prompts
    from dew.data.text import tokenizer_for
    from dew.nn.progress import Progress
    from dew.objectives.rl.scheduler import scored_rows
    from dew.training import Layout, Trainer

    tokenizer = str(Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-chat")
    vocab = tokenizer_for(tokenizer).vocab_size

    def collected(objective):
        return RolloutScheduler.sampled(objective, lambda text, record: float(len(text)), groups=2,
                                        max_new_tokens=4, sampling=Sampling(temperature=1.3, top_k=5))

    tempered = GRPOObjective(TinyHead(vocab_size=vocab), 8 + 4 - 1, sampling_temperature=0.7)
    scheduler = collected(tempered)
    seen = []

    def rollout(state, batch, key, *, objective):
        packed = scheduler(state, batch, key, objective=objective)
        seen.append((np.asarray(packed[OLD_LOG_PROBS_KEY]),
                     scored_rows(tempered, state.variables, packed, Progress(state.updates))))
        return packed

    rows = [{"prompt": "hi", "data_source": "rule", "ground_truth": "a"}] * 8
    data = Memory(rows).filter_map(prompts.encode(tokenizer, max_prompt_len=8)).batch(8)
    Trainer(tempered, optax.sgd(0.0), key=jax.random.key(0),
            advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), rollout=rollout)).fit(data,
                                                                                                      steps=2)
    assert len(seen) == 2
    for proximal, scored in seen:
        np.testing.assert_array_equal(proximal, scored)


COUNT_HIGH = 11
"""The counting language's top id over test_scenario_learning's rule (`counted`): eight ids, each token
following its predecessor by one, wrapping from COUNT_HIGH back to the rule's LOW, so a policy that draws at
random already follows it one time in eight and its reward is never sparse."""
COUNT_RUNS, COUNT_STEPS, COUNT_GROUPS, COUNT_TOKENS = 21, 80, 8, 4
"""A GRPO policy's runs, each its own initialization and prompts, and each run's updates over eight prompts
of two tokens, `COUNT_GROUPS` completions of `COUNT_TOKENS` a prompt: the runs `learning_gate.units_for`
sizes from a pilot of 96 (runs 1000 to 1095 on armada's CPUs, its contrasts' mean 1.90 and spread 0.47)."""


def counting_reward(text: str, record) -> float:
    """The share of a completion's tokens that follow the language's rule from the token before, the
    prompt's last for the first (its record's `ground_truth`)."""
    from test_scenario_learning import counted

    previous = int(record.ground_truth)
    followed = []
    for token in (int(word) for word in text.split()):
        followed.append(token == counted([[previous]], 2, high=COUNT_HIGH)[0, 1])
        previous = token
    return float(np.mean(followed)) if followed else 0.0


def counting_prompts(seed) -> dict:
    """Eight two-token prompts of the language from drawn first ids, each record naming its last token."""
    from test_scenario_learning import LOW, counted

    prompts = counted(np.random.default_rng(seed).integers(LOW, COUNT_HIGH, size=(8, 1)), 2, high=COUNT_HIGH)
    return {PROMPT_KEY: prompts, LENGTH_KEY: np.full(8, 2, np.int32),
            SOURCE_KEY: np.stack([_utf8("count", 8) for _ in prompts]),
            TRUTH_KEY: np.stack([_utf8(str(int(last)), 8) for last in prompts[:, -1]]),
            INFO_KEY: np.stack([_utf8("", 8) for _ in prompts])}


# Its 21 runs (about 9 s each on armada's CPU) trained as map tasks of seven (`learning_gate.assert_learns`).
@pytest.mark.shards(units=21, per_task=7)
def test_a_grpo_policy_rewarded_for_its_language_learns_it():
    """Language RL's scenario (docs/design/testing.md: collect rollouts, score them, update a policy): a
    policy drawing completions of two-token prompts, rewarded for each token that follows the counting
    language's rule (`counting_reward`), trained by GRPO on its own draws (`RolloutScheduler.sampled`),
    raises its held-out reward, the expected share of rule-following tokens it draws after 64 prompts no run
    trained on, each continuation on the rule so far, read off its own likelihoods (`per_token_log_probs`),
    no draw's noise; the spec's claim at no margin past it, over independent runs, each from its own
    initialization and prompts (`scenario_contract.held_out_measures`), as the learning gate judges a
    learning claim (`learning_gate.assert_learns`)."""
    import itertools

    import optax
    from learning_gate import assert_learns
    from scenario_contract import held_out_measures
    from test_scenario_learning import LOW, counted

    from dew.data.dataset import Loader, replayed

    objective = GRPOObjective(TinyHead(vocab_size=COUNT_HIGH + 1), 2 + COUNT_TOKENS - 1)
    rollout = RolloutScheduler.sampled(objective, counting_reward, groups=COUNT_GROUPS,
                                       max_new_tokens=COUNT_TOKENS, sampling=Sampling(temperature=1.0))
    scored = jax.jit(objective.per_token_log_probs)

    def reward(variables, rows) -> float:
        return float(jnp.mean(jnp.exp(scored(objective.model_variables(variables), rows)[:, 1:])))

    def held_out(run: int):
        starts = np.random.default_rng([run, 10_000]).integers(LOW, COUNT_HIGH, size=(64, 1))
        return jnp.asarray(counted(starts, 2 + COUNT_TOKENS, high=COUNT_HIGH))

    def loader(run: int):
        def prompts(partition):
            return (counting_prompts([run, step]) for step in itertools.count())
        return Loader(replayed(prompts), None, batch=8, records=None)

    def gains(runs):
        before, after = held_out_measures(objective, optax.adam(1e-2), loader, held_out, runs=runs,
                                          steps=COUNT_STEPS, measure=reward,
                                          advanced=TrainerAdvanced(rollout=rollout))
        return {"training raises the held-out reward": np.log(after / before)}

    assert_learns(gains, "a GRPO policy learning its language", units=COUNT_RUNS)


OPRD_SEEDS = 32
"""Check 1's declared seeds for on-policy reverse distillation's projected surrogate against its dense
formula."""


def _oprd_drawn(seed):
    """Two rows of five tokens over a vocabulary of 16, each token's support four of its ids (two padded on
    one, one token's target ignored), its teacher's log-probabilities, its ascent weight and a cotangent."""
    rng = np.random.default_rng([0x0B7D, seed])
    rows, width, features, vocab, kept = 2, 5, 8, 16, 4
    ids = np.stack([np.stack([rng.choice(vocab, kept, replace=False) for _ in range(width)])
                    for _ in range(rows)])
    targets = np.where(rng.random((rows, width)) < 0.5, ids[..., 0], ids[..., 1])
    ids[0, -1, 2:] = -1
    targets[1, 0] = -1
    return (jnp.asarray(rng.standard_normal((rows, width, features)), jnp.float32),
            jnp.asarray(rng.standard_normal((features, vocab)), jnp.float32), jnp.asarray(ids, jnp.int32),
            jnp.asarray(targets, jnp.int32),
            jnp.asarray(rng.standard_normal((rows, width, kept)), jnp.float32),
            jnp.asarray(rng.standard_normal((rows, width)), jnp.float32),
            jnp.asarray(rng.standard_normal(()), jnp.float32))


def _oprd_dense(logits, ids, targets, teacher, ascent):
    """The surrogate's formula over the full vocabulary's `logits` read at each support (the plain arm), and
    each token's projection of its ascent on its descent."""
    z = jnp.take_along_axis(logits, jnp.maximum(ids, 0), axis=-1)
    valid = (ids >= 0) & (targets >= 0)[..., None] & (ascent != 0)[..., None]
    log_pi = jax.nn.log_softmax(jnp.where(valid, z, -jnp.inf), axis=-1, where=valid)
    log_teacher = jax.nn.log_softmax(jnp.where(valid, teacher, -jnp.inf), axis=-1, where=valid)
    pi = jnp.where(valid, jnp.exp(log_pi), 0.0)
    ratio = jnp.where(valid, log_pi - log_teacher, 0.0)
    raw = jnp.where(valid, -pi * (ratio - jnp.sum(pi * ratio, axis=-1, keepdims=True)), 0.0)
    direction = raw / jnp.sqrt(jnp.sum(raw * raw, axis=-1, keepdims=True) + jnp.finfo(z.dtype).tiny)
    ascending = jnp.where(valid, ascent[..., None] * ((ids == targets[..., None]) - pi), 0.0)
    projection = jnp.where(jnp.any(valid, axis=-1), jnp.sum(ascending * direction, axis=-1), 0.0)
    coefficient = jax.lax.stop_gradient(jnp.maximum(projection, 0.0)[..., None] * direction)
    return -jnp.sum(coefficient * jnp.where(valid, z, 0.0)), projection


def test_on_policy_reverse_distillations_surrogate_is_its_dense_formula_over_each_support():
    """`chunked.oprd_surrogate_loss`, the head's support rows scored a block of tokens at a time and
    rematerialized, is as exact as its formula over the full vocabulary's logits read at each support, in
    its loss and its derivative in the hidden states (check 1); and a token whose ascent disagrees with the
    teacher's descent (`<g, d> <= 0`), or that has no support or an ignored target, moves nothing."""
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import oprd_surrogate_loss

    def blocked(hidden, matrix, ids, targets, teacher, ascent, cotangent):
        return with_gradients(lambda hidden: oprd_surrogate_loss(
            hidden, OutputTable(matrix, vocab_major=False), targets, ids, teacher, ascent)[0])(
            hidden, cotangent)

    def dense(hidden, matrix, ids, targets, teacher, ascent, cotangent):
        return with_gradients(lambda hidden: _oprd_dense(
            jnp.einsum("bsd,dv->bsv", hidden, matrix), ids, targets, teacher, ascent)[0])(hidden, cotangent)

    assert_as_exact(blocked, dense, _oprd_drawn, "on-policy reverse distillation's surrogate",
                    seeds=OPRD_SEEDS)
    hidden, matrix, ids, targets, teacher, ascent, _ = _oprd_drawn(0)
    _, projection = _oprd_dense(jnp.einsum("bsd,dv->bsv", hidden, matrix), ids, targets, teacher, ascent)
    gradient = jax.grad(lambda hidden: oprd_surrogate_loss(
        hidden, OutputTable(matrix, vocab_major=False), targets, ids, teacher, ascent)[0])(hidden)
    still = np.asarray(projection) <= 0
    assert still.any() and (~still).any() and not np.any(np.asarray(gradient)[still]), projection


def _on_policy(plain, initialize, batch_of):
    """Each seed's parameters and batch (`batch_of`), its old and behavior log-probabilities the policy's
    (`plain`'s), so each trained token's ascent in its log-probability is its advantage."""
    def drawn(seed):
        params = initialize(jax.random.key(seed))
        batch = batch_of(seed)
        policy = np.asarray(plain.packed_log_probs(params, batch))
        return params, {**batch, OLD_LOG_PROBS_KEY: policy, BEHAVIOR_LOG_PROBS_KEY: policy}
    return drawn


def _dense_terms(model, params, batch, temperature: float):
    """The policy's full logits at each id's prediction, tempered, the response mask, each trained id (-1
    else) and its ascent, its advantage: a dense formula's terms over a `TinyHead` policy."""
    ids = jnp.asarray(batch[IDS_KEY])
    # The head's product of the policy's states, at the parameters' precision (a float64 truth's).
    states = model.apply(params, ids, method=TinyHead.hidden_states)[:, :-1]
    logits = states @ params["params"]["lm_head"]["kernel"] / temperature
    mask = jnp.asarray(batch[RESPONSE_MASK_KEY], logits.dtype)
    targets = jnp.where(mask[:, 1:] != 0, ids[:, 1:], -1)
    ascent = (jnp.asarray(batch[ADVANTAGES_KEY], logits.dtype) * mask)[:, 1:]
    return logits, mask, targets, ascent


CENTERED_SEEDS = 64
"""Check 1's declared seeds for a GRPO step centering its scores against its policy term plus the correction's
dense formula: its loss a scalar a draw, one error each, which sixteen left inconclusive."""


def _centered_dense(logits, heads, sampler, targets, ascent):
    """Score centering's correction (Marek and Ryabinin, eq. 8) over the full vocabulary's `logits`: each
    trained token's ascent times `sum_{v in H} sg(q_v - rho p_v) log p_v`, `rho` the sampler's tail mass over
    the policy's."""
    log_p = jnp.take_along_axis(jax.nn.log_softmax(logits), jnp.maximum(heads, 0), axis=-1)
    valid = (heads >= 0) & (targets >= 0)[..., None] & (ascent != 0)[..., None]
    p = jax.lax.stop_gradient(jnp.where(valid, jnp.exp(log_p), 0.0))
    q = jnp.where(valid, jnp.exp(sampler), 0.0)
    q_tail, p_tail = 1.0 - jnp.sum(q, axis=-1), 1.0 - jnp.sum(p, axis=-1)
    rho = jnp.where(p_tail > 0, q_tail / jnp.where(p_tail > 0, p_tail, 1.0), 0.0)
    coefficient = jax.lax.stop_gradient(jnp.where(valid, q - rho[..., None] * p, 0.0))
    return jnp.sum(ascent[..., None] * coefficient * jnp.where(valid, log_p, 0.0))


def _centered_batch(seed):
    """Three rows of twelve ids over a vocabulary of 16, each trained after its fourth (a row's last three
    not), and each id's sampler head of four: the likeliest of a drawn distribution with their
    log-probabilities, a quarter of the heads cut to three (-1, -inf past them)."""
    rng = np.random.default_rng([0x5C0E, seed])
    rows, width, vocab, kept = 3, 12, 16, 4
    ids = rng.integers(1, vocab, (rows, width))
    drawn = rng.standard_normal((rows, width, vocab)) * 2.0
    log_q = drawn - np.log(np.sum(np.exp(drawn), axis=-1, keepdims=True))
    heads = np.argsort(-log_q, axis=-1)[..., :kept]
    sampler = np.take_along_axis(log_q, heads, axis=-1)
    cut = rng.random((rows, width)) < 0.25
    heads[..., -1] = np.where(cut, -1, heads[..., -1])
    sampler[..., -1] = np.where(cut, -np.inf, sampler[..., -1])
    mask = np.zeros((rows, width), np.float32)
    mask[:, 4:] = 1
    mask[-1, -3:] = 0
    return {IDS_KEY: ids.astype(np.int32), SEGMENT_IDS_KEY: np.ones((rows, width), np.int32),
            POSITIONS_KEY: np.broadcast_to(np.arange(width, dtype=np.int32), (rows, width)).copy(),
            RESPONSE_MASK_KEY: mask,
            ADVANTAGES_KEY: np.repeat(rng.standard_normal((rows, 1)), width, axis=1).astype(np.float32),
            HEAD_IDS_KEY: heads.astype(np.int32), HEAD_LOG_PROBS_KEY: sampler.astype(np.float32)}


def test_a_grpo_step_centering_its_scores_adds_the_correction_of_its_policy_terms_own_ascent():
    """A GRPO step with `score_centering` (its old and behavior likelihoods the policy's, so each trained
    token's ascent in its log-probability is its advantage) is its policy term plus score centering's
    correction (`chunked.centered_score_loss`, the head's rows scored a block of tokens at a time) as its
    dense formula over the policy's full logits, tempered as the sampler's, reduced over the policy term's
    tokens, in its loss and its parameters' gradient (check 1); a batch holding no heads is refused."""
    from dew.objectives.base import Step

    vocab, width, temperature = 16, 12, 0.7
    model = TinyHead(vocab_size=vocab)
    plain = GRPOObjective(model, width - 1, sampling_temperature=temperature)
    centering = GRPOObjective(model, width - 1, sampling_temperature=temperature, score_centering=True)
    initialize = jax.jit(plain.init)

    drawn = _on_policy(plain, initialize, _centered_batch)

    def loss(objective, params, batch):
        step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=None)
        return objective.loss(params, batch, step)[0].mean()[0]

    def correction(params, batch):
        logits, mask, targets, ascent = _dense_terms(model, params, batch, temperature)
        total = _centered_dense(logits, jnp.asarray(batch[HEAD_IDS_KEY])[:, 1:],
                                jnp.asarray(batch[HEAD_LOG_PROBS_KEY], logits.dtype)[:, 1:], targets, ascent)
        return total / jnp.sum(mask)

    def centered(params, batch):
        return jax.value_and_grad(lambda params: loss(centering, params, batch))(params)

    def formula(params, batch):
        return jax.value_and_grad(
            lambda params: loss(plain, params, batch) + correction(params, batch))(params)

    assert_as_exact(centered, formula, drawn, "a GRPO step centering its scores", seeds=CENTERED_SEEDS)
    params, batch = drawn(0)
    with pytest.raises(ValueError):
        loss(centering, params, {key: value for key, value in batch.items() if key != HEAD_IDS_KEY})


def test_a_packed_rollout_batch_counts_its_tokens_as_its_scorer_lays_them_out():
    """A packed rollout batch (`pack`), which holds no text field, counts its tokens as the scorer lays its
    rows out (`packed_coordinates`): each chain's real inputs (`real_lengths`) and each row's sampled ids,
    the targets its loss scores (`scored_tokens`), none of a prompt's (row 17565: each read a text field,
    refusing a PPO actor's batch)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.rl.sessions import Call, Session, Status, pack

    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=16, dtype="float32")
    objective = GRPOObjective(model, 15)
    calls = (Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0),
             Call((4, 5), (6, 7, 1), (-0.5,) * 3, "stop", 0), Call((1, 2), (3,), (-1.5,), "stop", 0))
    batch = pack([Session("t", str(group), group, 0, (call,), Status.COMPLETED, 1.0)
                  for group, call in enumerate(calls)], 16, rows=2)
    np.testing.assert_array_equal(np.sort(objective.real_lengths(batch)),
                                  sorted(len(call.prompt) + len(call.tokens) for call in calls))
    scored = objective.scored_tokens(batch)
    assert scored.shape == (2,) and int(scored.sum()) == sum(len(call.tokens) for call in calls), scored


def test_a_packed_session_carries_each_sampled_ids_head_at_its_column():
    """A session's calls recording their sampler's heads (`Draw.head_ids`, `head_log_probs`) pack them at
    their sampled ids' columns (`HEAD_IDS_KEY`, `HEAD_LOG_PROBS_KEY`), every other column of no mass; a
    head of another size than its id's tokens, or an id of no mass holding a probability, is refused. A pack
    of none but sessions its truncation masks keeps the heads' columns, of no mass, as a trainable pack's of
    the same shapes (row 17700: it dropped them, and score centering refused the batch). A pack under score
    centering (`centered`) whose trained call recorded no head, or heads of absent entries alone, is refused,
    the masked session's heads beside it giving the columns or not, as its ids would read heads of no mass
    (row 17775: the masked session's heads alone gave the trained ids empty heads, and centering corrected
    none of them)."""
    from dew.objectives.rl.sessions import Call, Session, Status, pack

    heads = ((3, 5, -1), (7, 2, 1))
    logs = ((-0.25, -1.5, -np.inf), (-0.5, -1.0, -3.0))
    call = Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0, head_ids=heads, head_log_probs=logs)
    packed = pack([Session("t", "g", 0, 0, (call,), Status.COMPLETED, 1.0)], 8, rows=1)
    sampled = np.asarray(packed[RESPONSE_MASK_KEY][0]) != 0
    np.testing.assert_array_equal(packed[HEAD_IDS_KEY][0][sampled], np.asarray(heads))
    np.testing.assert_array_equal(packed[HEAD_LOG_PROBS_KEY][0][sampled], np.asarray(logs, np.float32))
    assert (packed[HEAD_IDS_KEY][0][~sampled] == -1).all()
    assert np.isneginf(packed[HEAD_LOG_PROBS_KEY][0][~sampled]).all()
    masked = pack([Session("t", "g", 0, 0, (call,), Status.TRUNCATED, 1.0)], 8, rows=1, truncation="mask")
    assert not np.asarray(masked[RESPONSE_MASK_KEY]).any()
    assert {key: np.shape(value) for key, value in masked.items()} == {
        key: np.shape(value) for key, value in packed.items()}
    assert (masked[HEAD_IDS_KEY] == -1).all() and np.isneginf(masked[HEAD_LOG_PROBS_KEY]).all()
    truncated = Session("t", "g", 0, 0, (call,), Status.TRUNCATED, 1.0)
    headless = Session("t", "g", 0, 1, (Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0),),
                       Status.COMPLETED, 1.0)
    assert set(pack([truncated], 8, rows=1, centered=True)) == set(masked)
    assert set(pack([truncated, headless], 8, rows=2)) >= {HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY}
    absent = ((-1, -1, -1), (-1, -1, -1))
    massless = Session("t", "g", 0, 2, (Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0, head_ids=absent,
                                             head_log_probs=((-np.inf,) * 3,) * 2),), Status.COMPLETED, 1.0)
    for sessions in ([truncated, headless], [headless], [massless]):
        with pytest.raises(ValueError):
            pack(sessions, 8, rows=2, centered=True)
    # Empty and all-masked headless packs carry no trained tokens, so public `pack(..., centered=True)` keeps
    # accepting them (whereas learner admission still requires the head columns the loss reads).
    truncated_headless = Session("t", "g", 0, 3, (Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0),),
                                 Status.TRUNCATED, 1.0)
    assert HEAD_IDS_KEY not in pack([], 8, rows=2, centered=True)
    assert HEAD_IDS_KEY not in pack([truncated_headless], 8, rows=1, centered=True)
    completed = Session("t", "g", 0, 0, (call,), Status.COMPLETED, 1.0)
    from dew.objectives.rl import pack as exported_pack

    np.testing.assert_array_equal(exported_pack([completed], 8, rows=1, centered=True)[HEAD_IDS_KEY],
                                  packed[HEAD_IDS_KEY])
    for wrong in ({"head_ids": heads[:1], "head_log_probs": logs[:1]},
                  {"head_ids": heads, "head_log_probs": ((-0.25, -1.5, -2.0), logs[1])}):
        with pytest.raises(ValueError):
            Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0, **wrong)


@pytest.mark.parametrize("ingress", ["handed to it", "made by its rollout"])
def test_a_run_centering_its_scores_refuses_a_batch_trained_on_ids_of_no_head(ingress):
    """A GRPO run centering its scores, its batch packed elsewhere and handed to it (`Trainer.fit` over
    arrays whole) or made by a rollout of its own (any callable, `TrainerAdvanced.rollout`): one whose every
    trained call recorded its sampler's head (including legitimate `-inf` absence on a nonnegative id) trains,
    while headless tokens, missing head columns on an empty pack, or mixed finite + NaN/+inf entries on a
    nonnegative id are refused before placement (`Objective.admit`, `sessions.centered_heads`; rows 17793,
    17838). `PPOObjective` and `DistillationObjective` delegate admission to their wrapped objective."""
    import optax

    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.rl import PPOObjective, ValueHead
    from dew.objectives.rl.sessions import Call, Session, Status, pack
    from dew.training import Layout, Trainer

    def session(index: int, **head) -> Session:
        return Session("t", "g", 0, index, (Call((1, 2, 3), (5, 2), (-0.25, -1.0), "length", 0, **head),),
                       Status.COMPLETED, 1.0)

    head = {"head_ids": ((3, 5, -1), (7, 2, 1)),
            "head_log_probs": ((-0.25, -1.5, -np.inf), (-0.5, -1.0, -3.0))}

    def fit_batch(packed):
        made = None if ingress == "handed to it" else lambda policy, batch, key, *, objective: packed
        trainer = Trainer(GRPOObjective(TinyHead(vocab_size=16), 7, score_centering=True), optax.sgd(0.1),
                          key=jax.random.key(0), advanced=TrainerAdvanced(layout=Layout(min_shard=1),
                                                                          rollout=made))
        return trainer.fit(packed, steps=1)

    rows = jax.device_count()
    valid = pack([session(0, **head), session(1, **head)], 8, rows=rows)
    # Legitimate `-inf` absence on a nonnegative id alongside a finite entry is admitted.
    with_absent = {**valid, HEAD_LOG_PROBS_KEY: valid[HEAD_LOG_PROBS_KEY].copy()}
    sampled_pos = np.nonzero(with_absent[RESPONSE_MASK_KEY] != 0)
    with_absent[HEAD_LOG_PROBS_KEY][sampled_pos[0][0], sampled_pos[1][0], 1] = -np.inf
    assert int(fit_batch(with_absent).step) == 1
    with pytest.raises(ValueError):
        fit_batch(pack([session(0, **head), session(1)], 8, rows=rows))
    with pytest.raises(ValueError):
        fit_batch(pack([], 8, rows=rows))
    for corrupt in (np.nan, np.inf):
        bad = {**valid, HEAD_LOG_PROBS_KEY: valid[HEAD_LOG_PROBS_KEY].copy()}
        bad[HEAD_LOG_PROBS_KEY][sampled_pos[0][0], sampled_pos[1][0], 1] = corrupt
        with pytest.raises(ValueError):
            fit_batch(bad)
    valid_pack = pack([session(0, **head)], 8, rows=1)
    bad_pack = pack([session(0, **head), session(1)], 8, rows=2)
    ppo = PPOObjective(TinyHead(vocab_size=16), 7, critic=ValueHead(TinyHead(vocab_size=16)),
                       score_centering=True)
    distilled = DistillationObjective(
        student=GRPOObjective(TinyHead(vocab_size=16), 7, score_centering=True),
        teacher=GRPOObjective(TinyHead(vocab_size=16), 7),
    )
    for wrapped in (ppo, distilled):
        wrapped.check(valid_pack)
        with pytest.raises(ValueError):
            wrapped.check(bad_pack)

    # Row 18750: scored logits width (`CausalTransformer.output_vocab`) bounds sampler head ids at learner
    # admission, while `pack(..., centered=True)` remains model-independent.
    from dew.nn.backbones.causal_transformer import CausalTransformer

    padded_model = CausalTransformer(vocab_size=32, output_vocab=16, emb_features=16, num_layers=1,
                                     num_heads=2, mlp_features=32, max_seq_len=16, dtype=jnp.float32)
    padded_head = {"head_ids": ((3, 16, -1), (7, 2, 1)),
                   "head_log_probs": ((-0.25, -1.5, -np.inf), (-0.5, -1.0, -3.0))}
    padded_pack = pack([session(0, **padded_head), session(1, **padded_head)], 8, rows=rows, centered=True)

    def fit_padded(packed):
        made = None if ingress == "handed to it" else lambda policy, batch, key, *, objective: packed
        trainer = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                          key=jax.random.key(0), advanced=TrainerAdvanced(layout=Layout(min_shard=1),
                                                                          rollout=made))
        return trainer.fit(packed, steps=1)

    assert int(fit_padded(valid).step) == 1
    with pytest.raises(ValueError):
        fit_padded(padded_pack)
    _check_device_step_centered_admission(padded_model, valid, rows, rollout=ingress != "handed to it")


def _check_device_step_centered_admission(padded_model, valid: dict, rows: int, *, rollout: bool) -> None:
    """Row 18751: a `.batch(...).map(DeviceStep(...))` pipeline (handed or rollout, main loop and
    `Cooldowns` branch) preserves pre-transform token bounds checks and enforces centered-head schema/values
    (including `output_vocab`) at the transform-to-learner boundary without running `DeviceStep` eagerly."""
    import optax
    from jax.core import Tracer

    from dew.data import Memory
    from dew.data.pipeline import DeviceStep, Pipeline
    from dew.training import Cooldowns, Layout, Trainer

    eager_calls = 0

    class AssembleHeads(DeviceStep):
        def __call__(self, batch):
            nonlocal eager_calls
            if not isinstance(batch[IDS_KEY], Tracer):
                eager_calls += 1
            mask = batch[RESPONSE_MASK_KEY]
            ids = jnp.broadcast_to(jnp.asarray([3, 5, -1], jnp.int32), (*mask.shape, 3))
            lps = jnp.broadcast_to(jnp.asarray([-0.25, -1.5, -jnp.inf], jnp.float32), (*mask.shape, 3))
            return {**batch, HEAD_IDS_KEY: ids, HEAD_LOG_PROBS_KEY: lps}

    class CorruptHeads(DeviceStep):
        def __init__(self, mode: str):
            self.mode = mode

        def __call__(self, batch):
            if self.mode == "oob_vocab":
                return {**batch, HEAD_IDS_KEY: batch[HEAD_IDS_KEY].at[..., 0].set(16)}
            if self.mode == "nan":
                return {**batch, HEAD_LOG_PROBS_KEY: batch[HEAD_LOG_PROBS_KEY].at[..., 0].set(jnp.nan)}
            return {**batch, HEAD_LOG_PROBS_KEY: jnp.full_like(batch[HEAD_LOG_PROBS_KEY], -jnp.inf)}

    class CorruptWhenFlagged(DeviceStep):
        def __call__(self, batch):
            flag = batch["corrupt_step"][:, None, None] != 0
            corrupted = jnp.where(flag, jnp.int32(16), batch[HEAD_IDS_KEY])
            return {k: v for k, v in batch.items() if k != "corrupt_step"} | {HEAD_IDS_KEY: corrupted}

    class DropHeads(DeviceStep):
        def __call__(self, batch):
            return {k: v for k, v in batch.items() if k != HEAD_IDS_KEY}

    def run_pipeline(source_batch: dict, step: DeviceStep, *, cooldowns=None,
                     extra_columns: dict | None = None, returned: dict | None = None,
                     steps: int = 1, validation=None, tracker=None, log_every: int = 100):
        columns = {k: np.concatenate([np.asarray(v), np.asarray(v)], axis=0) for k, v in source_batch.items()}
        if extra_columns:
            columns |= extra_columns
        chain = Pipeline(Memory(columns)).repeat().batch(rows).map(step)
        payload = source_batch if returned is None else returned
        made = (None if not rollout else
                lambda policy, batch, key, *, objective, src=payload: {
                    k: np.asarray(v) for k, v in src.items()})
        opt = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1) if cooldowns else optax.sgd(0.1)
        trainer = Trainer(GRPOObjective(padded_model, 7, score_centering=True), opt,
                          key=jax.random.key(0), tracker=tracker,
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1), rollout=made))
        return trainer.fit(chain, steps=steps, log_every=log_every, eval_every=100,
                           cooldowns=cooldowns, validation=validation)

    headless = {k: v for k, v in valid.items() if k not in (HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY)}
    assert int(run_pipeline(headless, AssembleHeads()).step) == 1
    assert eager_calls == 0
    for mode in ("oob_vocab", "nan", "empty_mass"):
        with pytest.raises(ValueError):
            run_pipeline(valid, CorruptHeads(mode))
    with pytest.raises(ValueError):
        run_pipeline(valid, DropHeads())
    oob_tokens = {**headless, IDS_KEY: np.asarray(headless[IDS_KEY]).copy()}
    oob_tokens[IDS_KEY][0, 0] = 32
    with pytest.raises(ValueError):
        run_pipeline(headless if rollout else oob_tokens, AssembleHeads(),
                     returned=oob_tokens if rollout else None)
    if not rollout:
        from recording import RecordingTracker

        flags = np.concatenate([np.zeros(rows, np.int32), np.ones(rows, np.int32)], axis=0)
        val = {"val": {PROMPT_KEY: np.asarray(valid[IDS_KEY]), LENGTH_KEY: np.full((rows,), 4, np.int32)}}
        tracker = RecordingTracker()
        with pytest.raises(ValueError):
            run_pipeline(valid, CorruptWhenFlagged(), cooldowns=Cooldowns(at=(1,), length=1),
                         extra_columns={"corrupt_step": flags}, steps=2, validation=val,
                         tracker=tracker, log_every=1)
        assert any(step == 1 for step, _ in tracker.scalars), tracker.scalars
        assert not any(name.startswith("cooldown/") for _, scalars in tracker.scalars
                       for name in scalars), tracker.scalars


OPRD_GRPO_SEEDS = 16
"""Check 1's declared seeds for a GRPO step with on-policy reverse distillation against its policy term plus
the surrogate's dense formula."""


def _distilled_batch(seed):
    """Three rows of twelve ids over a vocabulary of 16, each trained after its fourth (a row's last three
    not), its old and behavior log-probabilities left to the policy's, and each id's student top-4
    support, most holding the id, with its teacher's log-probabilities."""
    rng = np.random.default_rng([0x0B7E, seed])
    rows, width, vocab, kept = 3, 12, 16, 4
    ids = rng.integers(1, vocab, (rows, width))

    def support_of(token, inside: bool):
        others = rng.choice(np.setdiff1d(np.arange(vocab), [token]), kept - inside, replace=False)
        return np.concatenate([[token], others]) if inside else others

    support = np.stack([np.stack([support_of(token, rng.random() < 0.7) for token in row]) for row in ids])
    mask = np.zeros((rows, width), np.float32)
    mask[:, 4:] = 1
    mask[-1, -3:] = 0
    return {IDS_KEY: ids.astype(np.int32), SEGMENT_IDS_KEY: np.ones((rows, width), np.int32),
            POSITIONS_KEY: np.broadcast_to(np.arange(width, dtype=np.int32), (rows, width)).copy(),
            RESPONSE_MASK_KEY: mask,
            ADVANTAGES_KEY: np.repeat(rng.standard_normal((rows, 1)), width, axis=1).astype(np.float32),
            DISTILLED_SUPPORT_KEY: support.astype(np.int32),
            TEACHER_LOG_PROBS_KEY: rng.standard_normal((rows, width, kept)).astype(np.float32)}


def test_a_grpo_step_distilling_on_policy_adds_the_surrogate_of_its_policy_terms_own_ascent():
    """A GRPO step with `oprd_lambda` (its old and behavior likelihoods the policy's, so each trained token's
    ascent in its log-probability is its advantage) is its policy term plus that weight times the projected
    surrogate's dense formula over the policy's full logits at each id's support, tempered as the sampler's,
    reduced over the policy term's tokens, in its loss and its parameters' gradient (check 1); and past its
    decay's updates it is its policy term alone."""
    from dew.objectives.base import Step

    vocab, width, weight, temperature = 16, 12, 0.5, 0.7
    model = TinyHead(vocab_size=vocab)
    plain = GRPOObjective(model, width - 1, sampling_temperature=temperature)
    distilling = GRPOObjective(model, width - 1, sampling_temperature=temperature, oprd_lambda=weight,
                               oprd_decay_steps=4)
    initialize = jax.jit(plain.init)

    drawn = _on_policy(plain, initialize, _distilled_batch)

    def loss(objective, params, batch, updates=0):
        step = Step(step=jnp.asarray(updates), key=jax.random.key(0), ema=None)
        return objective.loss(params, batch, step)[0].mean()[0]

    def surrogate(params, batch):
        logits, mask, targets, ascent = _dense_terms(model, params, batch, temperature)
        total, _ = _oprd_dense(logits, jnp.asarray(batch[DISTILLED_SUPPORT_KEY])[:, 1:], targets,
                               jnp.asarray(batch[TEACHER_LOG_PROBS_KEY], logits.dtype)[:, 1:], ascent)
        return total / jnp.sum(mask)

    def distilled(params, batch):
        return jax.value_and_grad(lambda params: loss(distilling, params, batch))(params)

    def formula(params, batch):
        return jax.value_and_grad(
            lambda params: loss(plain, params, batch) + weight * surrogate(params, batch))(params)

    assert_as_exact(distilled, formula, drawn, "a GRPO step distilling on-policy", seeds=OPRD_GRPO_SEEDS)
    params, batch = drawn(0)
    assert float(loss(distilling, params, batch, updates=4)) == float(loss(plain, params, batch))
    # A teacher column of one entry a token would broadcast to a uniform teacher over each support.
    with pytest.raises(ValueError):
        loss(distilling, params, {**batch, TEACHER_LOG_PROBS_KEY: batch[TEACHER_LOG_PROBS_KEY][..., :1]})
