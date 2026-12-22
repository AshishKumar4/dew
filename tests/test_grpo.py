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

    # Row 18991: `Synchronous` resolves rescoring dynamically from the live actor objective rather than
    # freezing construction-time `sampling_temperature` (so a collector built at 1.0 still rescores when
    # invoked under a 0.7 live objective, and vice versa).
    from dew.objectives.rl import scheduler as sched_mod, sessions as sessions_mod

    plain_obj = GRPOObjective(TinyHead(vocab_size=vocab), 8 + 4 - 1, sampling_temperature=1.0)
    plain_sched = collected(plain_obj)
    tr_temp = Trainer(tempered, optax.sgd(0.0), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    st_temp, _, _ = tr_temp.place()
    first_prompt = next(iter(data))
    live_packed = plain_sched(st_temp, first_prompt, jax.random.key(11), objective=tempered)
    np.testing.assert_array_equal(
        np.asarray(live_packed[OLD_LOG_PROBS_KEY]),
        scored_rows(tempered, st_temp.variables, live_packed, Progress(st_temp.updates)))

    # Row 19005: penalized GRPO runs `advantages` once (never discarding a pre-penalty pack estimate), and
    # PPO runs `advantages` zero times (GAE alone owns PPO advantages) while keeping exact float64 parity.
    kl_grpo = GRPOObjective(TinyHead(vocab_size=vocab), 8 + 4 - 1, sampling_temperature=0.7, reward_kl=0.5)
    tr_kl = Trainer(kl_grpo, optax.sgd(0.0), key=jax.random.key(0),
                    advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    st_kl, _, _ = tr_kl.place()
    kl_sched = collected(kl_grpo)
    adv_calls = 0
    real_adv = sessions_mod.advantages

    def count_adv(*args, **kwargs):
        nonlocal adv_calls
        adv_calls += 1
        return real_adv(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sessions_mod, "advantages", count_adv)
        mp.setattr(sched_mod, "advantages", count_adv)
        kl_sched(st_kl, first_prompt, jax.random.key(12), objective=kl_grpo)
    assert adv_calls == 1, adv_calls
    _check_ppo_rescoring_and_kl_advantage_skip(sched_mod, sessions_mod)


def _check_ppo_rescoring_and_kl_advantage_skip(sched_mod, sessions_mod) -> None:
    """Row 17805 + 19005: PPOObjective's actor sampling_temperature and reward_kl flow through PPORollout /
    RolloutScheduler without running GRPO advantage estimation (`adv_calls == 0`)."""
    import dataclasses

    from episode_support import build_ppo

    from dew.nn.progress import Progress
    from dew.objectives.rl.ppo import RETURNS_KEY, PPOObjective
    from dew.objectives.rl.scheduler import scored_rows
    from dew.objectives.rl.sessions import RESPONSE_MASK_KEY, TOKEN_REWARDS_KEY

    adv_calls = 0
    real_adv = sessions_mod.advantages

    def count_adv(*args, **kwargs):
        nonlocal adv_calls
        adv_calls += 1
        return real_adv(*args, **kwargs)

    ppo_plain, plain_rollout = build_ppo(sampling_temperature=0.7)
    ppo_kl, kl_rollout = build_ppo(sampling_temperature=0.7, reward_kl=0.5)
    assert isinstance(ppo_plain.objective, PPOObjective) and isinstance(ppo_kl.objective, PPOObjective)
    assert not plain_rollout.reads_reference(ppo_plain.objective)
    assert kl_rollout.reads_reference(ppo_kl.objective)
    plain_state, _, _ = ppo_plain.place()
    task_batch = {"task_id": np.asarray([31, 32], np.int32)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sessions_mod, "advantages", count_adv)
        mp.setattr(sched_mod, "advantages", count_adv)
        ppo_packed = plain_rollout(plain_state, task_batch, jax.random.key(5), objective=ppo_plain.objective)
    assert adv_calls == 0, adv_calls
    rescored = scored_rows(ppo_plain.objective.actor, plain_state.variables, ppo_packed,
                           Progress(plain_state.updates), subtree="policy")
    np.testing.assert_array_equal(np.asarray(ppo_packed[OLD_LOG_PROBS_KEY]), rescored)

    kl_state, _, _ = ppo_kl.place()
    shifted_policy = jax.tree.map(
        lambda a: a + jnp.asarray(0.25, a.dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a,
        kl_state.variables["params"]["policy"])
    diverged_params = {**kl_state.variables["params"], "policy": shifted_policy}
    diverged = dataclasses.replace(kl_state, variables={**kl_state.variables, "params": diverged_params})
    unpenalized_batch = plain_rollout(diverged, task_batch, jax.random.key(5), objective=ppo_plain.objective)
    adv_calls = 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sessions_mod, "advantages", count_adv)
        mp.setattr(sched_mod, "advantages", count_adv)
        penalized_batch = kl_rollout(diverged, task_batch, jax.random.key(5), objective=ppo_kl.objective)
    assert adv_calls == 0, adv_calls
    ref_lp = scored_rows(ppo_kl.objective.actor, diverged.averaged, penalized_batch,
                         Progress(diverged.updates), subtree="policy")
    sampled_mask = np.asarray(penalized_batch[RESPONSE_MASK_KEY]) > 0
    expected_rewards = np.array(unpenalized_batch[TOKEN_REWARDS_KEY], np.float32, copy=True)
    expected_rewards[sampled_mask] -= (
        0.5 * (np.asarray(penalized_batch[OLD_LOG_PROBS_KEY], np.float64)[sampled_mask]
               - np.asarray(ref_lp, np.float64)[sampled_mask])).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(penalized_batch[TOKEN_REWARDS_KEY]), expected_rewards)
    assert not np.array_equal(np.asarray(penalized_batch[RETURNS_KEY]),
                              np.asarray(unpenalized_batch[RETURNS_KEY]))
    _check_scheduler_prefix_and_support_rescore(sched_mod, task_batch)


def _check_scheduler_prefix_and_support_rescore(sched_mod, task_batch) -> None:
    """Verify PPO critic `ForkedCalls` contract on live `share`, unified admission+pack share policy on phase
    switch, and unit-temperature synchronous rescoring when rollouts carry recorded top-p support."""
    import dataclasses

    import optax
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.progress import Progress
    from dew.objectives.rl.ppo import PPOObjective
    from dew.objectives.rl.scheduler import RolloutScheduler, Synchronous, scored_rows
    from dew.objectives.rl.sessions import FORK_PARENTS_KEY, SUPPORT_KEY, Call, Session, Status
    from dew.training import Layout, MeshSpec, Trainer

    class _NoForkCritic(nn.Module):
        @nn.compact
        def __call__(self, ids, *, segment_ids=None, positions=None, train: bool = False):
            del segment_ids, positions, train
            return jnp.zeros(ids.shape, jnp.float32)

    fork_actor = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2,
                                   mlp_features=16, max_seq_len=16)
    ppo_nofork = PPOObjective(fork_actor, 12, critic=_NoForkCritic())
    assert ppo_nofork.actor.shares_prefixes(train=True) and not ppo_nofork.shares_prefixes(train=True)
    assert sched_mod._objective_shares(ppo_nofork, fallback=True) is False
    assert sched_mod._objective_shares(ppo_nofork.actor, fallback=False) is True

    class _SupportCollector:
        width = 12

        def __init__(self, *, record_support: bool = True):
            self.record_support = record_support

        def rows(self, tasks: int, samples: int) -> int:
            return tasks * samples

        def collect(self, snapshot, tasks, samples: int):
            del snapshot
            out = []
            for task in tasks:
                group = []
                for idx in range(samples):
                    call = Call(
                        (1, 2, 3), (4, 5), (-1.0, -1.0), "stop", 0,
                        raw_log_probs=(-1.25, -1.75),
                        support=((4, 5, 6), (5, 6, 7)) if self.record_support else None,
                    )
                    group.append(Session(task=str(task.id), group=str(task.id), sample=idx, attempt=0,
                                         calls=(call,), reward=float(idx), status=Status.COMPLETED))
                out.append(group)
            return out

    actor_unit = GRPOObjective(fork_actor, 11, sampling_temperature=1.0)
    one_mesh = MeshSpec().build(jax.devices()[:1])
    unit_state, _, _ = Trainer(
        actor_unit, optax.sgd(0.0), mesh=one_mesh, key=jax.random.key(0),
        advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
    ).place()
    seen_shares: list[bool] = []
    real_planned = sched_mod.planned

    def spy_planned(*args, **kwargs):
        seen_shares.append(bool(kwargs.get("share")))
        return real_planned(*args, **kwargs)

    # Construction scorer refuses sharing (`ppo_nofork`), while live objective enables it (`actor_unit`).
    sched = RolloutScheduler(Synchronous(_SupportCollector()), groups=2, scorer=ppo_nofork,
                             support_capacity=24)
    rescores_pos = True
    assert sched.share is False and Synchronous(_SupportCollector(), rescores_pos).rescores_for(None)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sched_mod, "planned", spy_planned)
        packed = sched(unit_state, task_batch, jax.random.key(9), objective=actor_unit)
    assert seen_shares and all(seen_shares)
    assert FORK_PARENTS_KEY in packed and SUPPORT_KEY in packed
    expected_lp = scored_rows(actor_unit, unit_state.variables, packed, Progress(unit_state.updates))
    np.testing.assert_array_equal(np.asarray(packed[OLD_LOG_PROBS_KEY]), expected_lp)
    # Configuring `support_capacity` when the collected batch records no support must NOT trigger a
    # redundant policy forward; recorded `raw_log_probs` are reused directly.
    no_support_sched = RolloutScheduler(Synchronous(_SupportCollector(record_support=False)), groups=2,
                                        scorer=actor_unit, support_capacity=24)
    score_calls = 0

    def forbid_scored_rows(*_args, **_kwargs):
        nonlocal score_calls
        score_calls += 1
        raise AssertionError("unit-temperature synchronous rollout without support must not rescore")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sched_mod, "scored_rows", forbid_scored_rows)
        packed_plain = no_support_sched(unit_state, task_batch, jax.random.key(11), objective=actor_unit)
    assert score_calls == 0 and SUPPORT_KEY not in packed_plain
    _check_mixed_share_support_agreement(sched_mod, no_support_sched, unit_state, task_batch, actor_unit)
    # Invoking the same scheduler under `ppo_nofork` keeps `share=False` in both admission and pack.
    seen_shares.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sched_mod, "planned", spy_planned)
        packed_nf = sched(
            dataclasses.replace(unit_state, variables={"params": {"policy": unit_state.variables["params"]}}),
            task_batch, jax.random.key(10), objective=ppo_nofork,
        )
    assert seen_shares and not any(seen_shares)
    assert FORK_PARENTS_KEY not in packed_nf


def _check_mixed_share_support_agreement(sched_mod, no_support_sched, unit_state, task_batch,
                                         actor_unit) -> None:
    """Mixed multi-share batch: peer share records support while local share records none; `_packed` must
    not inject `OLD_LOG_PROBS_KEY` before `agreed_records`, and the agreed batch rescores uniformly."""
    from dew import _coordination
    from dew.nn.progress import Progress
    from dew.objectives.rl.scheduler import scored_rows
    from dew.objectives.rl.sessions import SUPPORT_KEY

    real_first_reader = sched_mod.first_reader_batch
    seen_before_rescore: list[bool] = []

    def spy_first_reader(mesh_in, batch_in):
        seen_before_rescore.append(OLD_LOG_PROBS_KEY in batch_in)
        return real_first_reader(mesh_in, batch_in)

    def peer_with_support(val):
        if isinstance(val, dict) and "support" in val:
            return [{"routing": None, "support": True, "documents": None, "head": None}, val]
        return [val]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_coordination, "from_every_process", peer_with_support)
        mp.setattr(sched_mod, "first_reader_batch", spy_first_reader)
        packed_mixed = no_support_sched(unit_state, task_batch, jax.random.key(12), objective=actor_unit)
    assert seen_before_rescore == [False], seen_before_rescore
    assert SUPPORT_KEY in packed_mixed and OLD_LOG_PROBS_KEY in packed_mixed
    expected_mixed_lp = scored_rows(actor_unit, unit_state.variables, packed_mixed,
                                    Progress(unit_state.updates))
    np.testing.assert_array_equal(np.asarray(packed_mixed[OLD_LOG_PROBS_KEY]), expected_mixed_lp)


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
    # Row 18765: non-integer `head_ids` (e.g. float32 3.5) are refused across host & compiled admission.
    from dew.objectives.rl.sessions import centered_heads, centered_heads_valid

    float_heads = {**batch, HEAD_IDS_KEY: np.asarray(batch[HEAD_IDS_KEY], np.float32) + 0.5}
    with pytest.raises(ValueError):
        centered_heads(float_heads)
    with pytest.raises(ValueError):
        centered_heads_valid(float_heads)
    with pytest.raises(ValueError):
        centering.admit(float_heads)
    _check_aligned_local_chunks_and_bounded_media()

    # Sparse `Observe(1000, ...)` with `DeviceStep` does not drain `read_taken` on non-due steps.
    _check_sparse_observe_device_step_drains()


def _check_aligned_local_chunks_and_bounded_media() -> None:
    """Rows 19088, 19089, 19191, 19282: `aligned_local_chunks` preserves per-shard coordinates (including
    diagonal 2x2 data x sequence shards) and reshards complementary partial shardings onto a common ownership
    plan, decided as one answer for the pool, while `Field.bounded` checks device batches with a 2-scalar
    reduction outside `executable_only`."""
    from types import SimpleNamespace
    from typing import NamedTuple

    from dew.inputs.spec import Field
    from dew.nn import inputs as inputs_mod
    from dew.nn.blocks import TokenTable
    from dew.nn.inputs import MEDIA_INDEX_FIELDS, ModelInputs, aligned_local_chunks
    from dew.telemetry.compiles import executable_only

    img_key = MEDIA_INDEX_FIELDS[0]
    tok_arr = jnp.asarray([[1, 2, 99, 4], [3, 4, 5, 6], [6, 7, 8, 99], [9, 10, 11, 12]], jnp.int32)
    img_idx = np.asarray([[-1, -1, 0, -1], [-1, -1, -1, -1], [-1, -1, -1, 1], [-1, -1, -1, -1]], np.int32)

    class Device(NamedTuple):
        id: int
        process_index: int

    def held(values, indices, processes=(0, 0)):
        # An array split over a pool, its shards `indices`, one a device, each on its process: those of this
        # process (0) addressable.
        placed = dict(zip((Device(index, process) for index, process in enumerate(processes)), indices,
                          strict=True))
        return SimpleNamespace(
            shape=values.shape, ndim=values.ndim, size=values.size, dtype=values.dtype,
            is_fully_addressable=False,
            sharding=SimpleNamespace(devices_indices_map=lambda shape: placed),
            addressable_shards=[SimpleNamespace(index=index, data=values[index])
                                for device, index in placed.items() if device.process_index == 0])

    # Diagonal 2x2 shards: row block 0..2 owns cols 0..2, row block 2..4 owns cols 2..4 (different columns!).
    fake_diag_tok = held(tok_arr, [(slice(0, 2), slice(0, 2)), (slice(2, 4), slice(2, 4))])
    fake_partial_media = held(img_idx, [(slice(0, 2), slice(0, 4)), (slice(2, 4), slice(0, 4))])
    # Row 19282: whether a companion reshards is the pool's one answer, read off every process's shards: a
    # process whose own shards line up (process 0's companion holds every row) reshards beside a peer whose do
    # not (process 1's holds the rows of process 0's anchor shard), as that peer does.
    rows = [(slice(0, 2), slice(0, 4)), (slice(2, 4), slice(0, 4))]
    anchor_pooled = held(tok_arr, rows, processes=(0, 1))
    assert inputs_mod._owned_alike(anchor_pooled, held(img_idx, rows, processes=(0, 1)), 2)
    lined_here = held(img_idx, [(slice(0, 4), slice(0, 4)), rows[0]], processes=(0, 1))
    assert not inputs_mod._owned_alike(anchor_pooled, lined_here, 2)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(inputs_mod, "_is_partial_array",
                   lambda obj: obj is fake_diag_tok or obj is fake_partial_media)
        chunks = aligned_local_chunks({
            "tokens": fake_diag_tok, img_key: img_idx, "partial": fake_partial_media})
    assert len(chunks) == 2
    assert chunks[0][0] == (slice(0, 2), slice(0, 2))
    assert chunks[1][0] == (slice(2, 4), slice(2, 4))
    np.testing.assert_array_equal(chunks[0][1][img_key], img_idx[:2, :2])
    np.testing.assert_array_equal(chunks[1][1][img_key], img_idx[2:, 2:])
    np.testing.assert_array_equal(chunks[1][1]["partial"], img_idx[2:, 2:])
    # Complementary partial shardings (`seq`-split vs `data`-split) reshard onto a common ownership plan.
    mesh_2d = jax.make_mesh((2, 2), ("data", "seq"), devices=jax.devices()[:4])
    sh_seq = jax.sharding.NamedSharding(mesh_2d, jax.sharding.PartitionSpec(None, "seq"))
    sh_data = jax.sharding.NamedSharding(mesh_2d, jax.sharding.PartitionSpec("data", None))
    a_seq = jax.device_put(tok_arr, sh_seq)
    b_data = jax.device_put(jnp.asarray(img_idx), sh_data)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(inputs_mod, "_is_partial_array", lambda obj: isinstance(obj, jax.Array))
        # This process holds its first shard alone, as a pool of one device a process holds it.
        mp.setattr(inputs_mod, "_dedup_shards",
                   lambda arr: {tuple(p.start or 0 for p in arr.addressable_shards[0].index): (
                       arr.addressable_shards[0].index, arr.addressable_shards[0])})
        mp.setattr(inputs_mod, "_owned_boxes", lambda leaf, axes: {
            device.id: [inputs_mod._slice_bounds(index, leaf.shape, axes)]
            for device, index in leaf.sharding.devices_indices_map(leaf.shape).items()})
        comp_chunks = aligned_local_chunks({"a": a_seq, "b": b_data})
    assert len(comp_chunks) == 1
    sl0, ch0 = comp_chunks[0]
    np.testing.assert_array_equal(ch0["a"], np.asarray(tok_arr)[sl0])
    np.testing.assert_array_equal(ch0["b"], img_idx[sl0])

    field_mm = Field("text", (4,), table=TokenTable(rows=20, replaced=frozenset({99}), media=True))
    mi = ModelInputs(tok_arr, {img_key: jnp.asarray(img_idx)})
    field_mm.bounded(mi)
    with executable_only():
        field_mm.bounded(mi)


def _check_sparse_observe_device_step_drains() -> None:
    """Verify sparse `Observe(1000, ...)` with `DeviceStep` skips blocking `read_taken` drains on non-due
    steps compared to `Observe(1, ...)`."""
    import optax

    from dew.data import Memory
    from dew.data.pipeline import DeviceStep, Pipeline
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training import MeshSpec, Observe, Trainer, trainer as trainer_mod

    class _NoopDeviceStep(DeviceStep):
        def __call__(self, batch):
            return batch

    lm_model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2,
                                 mlp_features=16, max_seq_len=8, dtype="float32")
    lm_tr = Trainer(LMObjective(lm_model, 7), optax.sgd(0.01),
                    mesh=MeshSpec().build(jax.devices()[:1]), key=jax.random.key(0))
    real_read_taken = trainer_mod.read_taken

    def run_blocking_drains(observe_every: int):
        blocking = [0]

        def count_drains(*args, **kwargs):
            if kwargs.get("wait", True) and kwargs.get("agree", True):
                blocking[0] += 1
            return real_read_taken(*args, **kwargs)

        obs = Observe(observe_every, lambda st: int(st.step))
        lm_ds = Pipeline(Memory(
            [{"text": np.ones((8,), np.int32)} for _ in range(12)])).batch(2).map(_NoopDeviceStep())
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(trainer_mod, "read_taken", count_drains)
            lm_tr.fit(lm_ds, steps=3, log_every=100, observe=obs)
        return blocking[0], obs.values

    sparse_drains, sparse_vals = run_blocking_drains(1000)
    every_drains, every_vals = run_blocking_drains(1)
    assert sparse_vals == [(3, 3)], sparse_vals
    assert every_vals == [(1, 1), (2, 2), (3, 3)], every_vals
    assert every_drains - sparse_drains == 2, (sparse_drains, every_drains)


def _score_selected_table(h, mat, sc, bi, t_arg, hi_arg, hl_arg, lp_arg, as_arg, *,
                          tied: bool, temperature: float):
    """Shared `centered_score_loss` table scorer for Explicit vocab/embed sharding witnesses."""
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import centered_score_loss

    return centered_score_loss(
        h, OutputTable(mat, vocab_major=tied, scale=sc, bias=bi),
        t_arg, hi_arg, hl_arg, lp_arg, as_arg, temperature=temperature)[0]


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_a_grpo_step_centering_its_scores_on_an_explicit_vocab_mesh(tied):
    """Row 17804: vocab/embed-sharded `OutputTable` with `centered_score_loss` (`_selected_scoring`) under
    ordinary `DEFAULT_RULES` Explicit FSDP (`fsdp=4`) and 2D (`fsdp=2, tensor=2`) meshes accumulates
    unrounded partial contractions before one shared head epilogue (preserving BF16 untied/tied forward and
    backward parity), co-places FSDP `hidden` with replicated `ids`, chooses ring vs once-outside-scan table
    gather by byte cost, and avoids full-table all-gather on Blackwell `8x B300` FSDP."""
    import functools

    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_computes_the_oracle

    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    vocab, embed, rows, width, temperature = 512, 16, 4, 12, 0.7
    raw = _centered_batch(17804)

    def pad_r(arr):
        return np.concatenate([arr, arr[:1]], axis=0)

    rng = np.random.default_rng(17804 + int(tied))
    targets = jnp.asarray(rng.integers(0, vocab, size=(rows, width - 1), dtype=np.int32))
    head_ids = jnp.asarray(rng.integers(0, vocab, size=(rows, width - 1, 4), dtype=np.int32))
    head_lp_np = np.asarray(pad_r(raw[HEAD_LOG_PROBS_KEY])[:, 1:], np.float64)
    log_probs_np = np.asarray(rng.normal(size=(rows, width - 1)) - 2.0, np.float64)
    ascent_np = np.asarray(pad_r(raw[ADVANTAGES_KEY])[:, 1:] * pad_r(raw[RESPONSE_MASK_KEY])[:, 1:],
                           np.float64)
    score = functools.partial(_score_selected_table, tied=tied, temperature=temperature)

    with jax.enable_x64(new_val=True):
        head_lp = jnp.asarray(head_lp_np, jnp.float64)
        log_probs = jnp.asarray(log_probs_np, jnp.float64)
        ascent = jnp.asarray(ascent_np, jnp.float64)
        hidden = jnp.asarray(rng.normal(size=(rows, width - 1, embed)) * 0.3, jnp.float64)
        matrix = jnp.asarray(
            rng.normal(size=(vocab, embed) if tied else (embed, vocab)) * 0.3, jnp.float64)
        scale = jnp.asarray(rng.uniform(0.5, 1.5, size=(vocab,)), jnp.float64)
        bias = jnp.asarray(rng.normal(size=(vocab,)) * 0.1, jnp.float64)
        ref_val, ref_grads = jax.jit(jax.value_and_grad(score, argnums=(0, 1, 2, 3)))(
            hidden, matrix, scale, bias, targets, head_ids, head_lp, log_probs, ascent)
        cases = (
            (MeshSpec(fsdp=4, explicit=("fsdp",)).build(jax.devices()[:4]),
             P("fsdp", None),
             P("fsdp") if tied else P()),
            (MeshSpec(fsdp=2, tensor=2, explicit=("fsdp", "tensor")).build(jax.devices()[:4]),
             P(("fsdp", "tensor"), None) if tied else P("fsdp", "tensor"),
             P(("fsdp", "tensor")) if tied else P("tensor")),
        )
        for mesh, m_spec, vec_spec in cases:
            h_sh = jax.device_put(hidden, NamedSharding(mesh, P("fsdp", None, None)))
            m_sh = jax.device_put(matrix, NamedSharding(mesh, m_spec))
            s_sh = jax.device_put(scale, NamedSharding(mesh, vec_spec))
            b_sh = jax.device_put(bias, NamedSharding(mesh, vec_spec))
            t_sh = jax.device_put(targets, NamedSharding(mesh, P("fsdp", None)))
            hi_sh = jax.device_put(head_ids, NamedSharding(mesh, P("fsdp", None, None)))
            hl_sh = jax.device_put(head_lp, NamedSharding(mesh, P("fsdp", None, None)))
            lp_sh = jax.device_put(log_probs, NamedSharding(mesh, P("fsdp", None)))
            as_sh = jax.device_put(ascent, NamedSharding(mesh, P("fsdp", None)))
            with jax.set_mesh(mesh):
                sh_val, sh_grads = jax.jit(jax.value_and_grad(score, argnums=(0, 1, 2, 3)))(
                    h_sh, m_sh, s_sh, b_sh, t_sh, hi_sh, hl_sh, lp_sh, as_sh)
                compiled_sh = jax.jit(jax.value_and_grad(score, argnums=(0, 1, 2, 3))).lower(
                    h_sh, m_sh, s_sh, b_sh, t_sh, hi_sh, hl_sh, lp_sh, as_sh).compile()
            vocab_gathers = [inst for inst in hlo_instructions(compiled_sh).values()
                             if inst.op == "all-gather" and vocab in inst.dims and embed in inst.dims]
            assert not vocab_gathers, (mesh.shape, m_spec, vocab_gathers)
            assert_computes_the_oracle(np.asarray(sh_val), np.asarray(ref_val), f"loss tied={tied}",
                                       roundings=128)
            for name, got, want in zip(("hidden", "matrix", "scale", "bias"), sh_grads, ref_grads,
                                       strict=True):
                assert_computes_the_oracle(np.asarray(got), np.asarray(want), f"{name} tied={tied}",
                                           roundings=128)

    _check_bf16_coplaced_and_sm103_selected_head(
        tied, vocab, embed, width, temperature, targets, head_ids,
        jnp.asarray(head_lp_np, jnp.float32), jnp.asarray(log_probs_np, jnp.float32),
        jnp.asarray(ascent_np, jnp.float32))


def _check_bf16_coplaced_and_sm103_selected_head(
    tied: bool, vocab: int, embed: int, width: int, temperature: float,
    targets, head_ids, head_lp, log_probs, ascent,
) -> None:
    """Row 17804: verify BF16 untied/tied single-rounding forward+backward parity on `DEFAULT_RULES`
    Explicit FSDP with FSDP-sharded `hidden` beside replicated `ids` (co-placement), plus Blackwell
    `8x B300` (`sm103`) compiled forward+backward HLO communication and memory bounds."""
    import functools

    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import dew_path

    from dew.mesh import DEFAULT_RULES, logical_spec
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.training import MeshSpec

    rows = targets.shape[0]
    fsdp_mesh = MeshSpec(fsdp=4, explicit=("fsdp",)).build(jax.devices()[:4])
    model = CausalTransformer(vocab_size=vocab, emb_features=embed, num_layers=1, num_heads=2,
                              head_dim=embed // 2, mlp_features=32, max_seq_len=width,
                              tie_embeddings=tied, dtype="bfloat16")
    obj = GRPOObjective(model, width - 1, score_centering=True)
    params = obj.init(jax.random.key(17804))
    head_box = (params["params"]["embed_tokens"]["embedding"] if tied
                else params["params"]["lm_head"]["kernel"])
    head_axes = getattr(head_box, "names", ("vocab", "embed") if tied else ("embed", "vocab"))
    head_spec = logical_spec(head_axes, (vocab, embed) if tied else (embed, vocab),
                             rules=DEFAULT_RULES, mesh=fsdp_mesh)
    row3_spec = logical_spec(("activation_batch", None, None), (rows, width - 1, embed),
                             rules=DEFAULT_RULES, mesh=fsdp_mesh)
    vec_spec = P("fsdp") if tied else P()
    assert "fsdp" in head_spec and "fsdp" in row3_spec, (head_spec, row3_spec)
    rep = NamedSharding(fsdp_mesh, P())
    hl_f32, lp_f32, as_f32 = (x.astype(jnp.float32) for x in (head_lp, log_probs, ascent))
    score = functools.partial(_score_selected_table, tied=tied, temperature=temperature)
    vg = jax.value_and_grad(score, argnums=(0, 1, 2, 3))

    def unsharded_bf16(h, mat, sc, bi, hl, lp, as_):
        return vg(h, mat, sc, bi, targets, head_ids, hl, lp, as_)

    def sharded_bf16(h, mat, sc, bi, hl, lp, as_):
        # Co-placement witness: FSDP-sharded `hidden` beside REPLICATED `targets`/`head_ids` (`P()`).
        out, grads = vg(
            jax.sharding.reshard(h, NamedSharding(fsdp_mesh, row3_spec)),
            jax.sharding.reshard(mat, NamedSharding(fsdp_mesh, head_spec)),
            jax.sharding.reshard(sc, NamedSharding(fsdp_mesh, vec_spec)),
            jax.sharding.reshard(bi, NamedSharding(fsdp_mesh, vec_spec)),
            jax.sharding.reshard(targets, rep), jax.sharding.reshard(head_ids, rep),
            jax.sharding.reshard(hl, rep), jax.sharding.reshard(lp, rep),
            jax.sharding.reshard(as_, rep))
        return jax.sharding.reshard(out, rep), tuple(jax.sharding.reshard(g, rep) for g in grads)

    def draw_bf16(seed):
        r = np.random.default_rng(17804 + seed)
        return (
            jnp.asarray(r.normal(size=(rows, width - 1, embed)) * 0.3, jnp.bfloat16),
            jnp.asarray(r.normal(size=(vocab, embed) if tied else (embed, vocab)) * 0.3, jnp.bfloat16),
            jnp.asarray(r.uniform(0.5, 1.5, size=(vocab,)), jnp.float32),
            jnp.asarray(r.normal(size=(vocab,)) * 0.1, jnp.float32),
            hl_f32, lp_f32, as_f32,
        )

    with jax.default_matmul_precision("default"), jax.set_mesh(fsdp_mesh):
        assert_as_exact(sharded_bf16, dew_path(unsharded_bf16), draw_bf16,
                        f"bf16 explicit fsdp selected head tied={tied}", seeds=8)
    _check_spanning_bf16_and_jvp(tied, vocab, embed, rows, fsdp_mesh, head_spec, row3_spec, score)
    if tied:
        _check_oprd_support_only_overlap(vocab, embed, rows)
    _check_sm103_selected_head_hlo(tied, head_axes, score)


def _check_spanning_bf16_and_jvp(
    tied: bool, vocab: int, embed: int, rows: int, fsdp_mesh, head_spec, row3_spec, score,
) -> None:
    """Row 17804: verify BF16 hidden AND table gradient single-rounding across all 4 shards (orthogonal
    opposing-sign `span_h` and `mat_np` -> `dot == 0`, so both `d_states` across vocab shards and `d_table`
    across row shards suffer BF16 cancellation if rounded per hop), forward-mode `jax.jvp`, and conflicting
    Explicit specs (`P("fsdp", None, None)` vs `P(None, "fsdp")`)."""
    import math

    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import dew_path

    seq4 = 4
    shard_v, half = vocab // 4, embed // 2
    span_ids = jnp.broadcast_to(jnp.asarray([0, shard_v, 2 * shard_v, 3 * shard_v], jnp.int32),
                                (rows, seq4, 4))
    span_tg = jnp.ones((rows, seq4), jnp.int32)
    span_hl = jnp.full((rows, seq4, 4), -math.log(4.0), jnp.float32)
    span_lp = jnp.full((rows, seq4), -2.0, jnp.float32)
    span_as = jnp.ones((rows, seq4), jnp.float32)
    h_np = np.zeros((rows, seq4, embed), np.float32)
    for row_i, val in enumerate((64.0, 0.25, -64.0, 0.25)):
        h_np[row_i, :, :half] = val
    span_h = jnp.asarray(h_np, jnp.bfloat16)
    mat_np = np.zeros((vocab, embed), np.float32)
    mat_np[0, half:] = 64.0
    mat_np[shard_v, half:] = 0.25
    mat_np[2 * shard_v, half:] = -64.0
    mat_np[3 * shard_v, half:] = 0.25
    span_mat = jnp.asarray(mat_np if tied else mat_np.T, jnp.bfloat16)
    span_vg = jax.value_and_grad(score, argnums=(0, 1))
    conflict_2d = NamedSharding(fsdp_mesh, P(None, "fsdp"))
    conflict_3d = NamedSharding(fsdp_mesh, P(None, "fsdp", None))
    rep = NamedSharding(fsdp_mesh, P())
    row3_sh = NamedSharding(fsdp_mesh, row3_spec)
    head_sh = NamedSharding(fsdp_mesh, head_spec)

    def plain_jvp(h_, m_, dh_, dm_, hl_, lp_, as_):
        return jax.jvp(lambda h2, m2: score(h2, m2, None, None, span_tg, span_ids, hl_, lp_, as_),
                       (h_, m_), (dh_, dm_))[1]

    def sharded_jvp(h_, m_, dh_, dm_, hl_, lp_, as_):
        sh_tg = jax.sharding.reshard(span_tg, conflict_2d)
        sh_ids = jax.sharding.reshard(span_ids, conflict_3d)
        sh_hl = jax.sharding.reshard(hl_, conflict_3d)
        sh_lp = jax.sharding.reshard(lp_, conflict_2d)
        sh_as = jax.sharding.reshard(as_, conflict_2d)
        tan = jax.jvp(
            lambda h2, m2: score(h2, m2, None, None, sh_tg, sh_ids, sh_hl, sh_lp, sh_as),
            (jax.sharding.reshard(h_, row3_sh), jax.sharding.reshard(m_, head_sh)),
            (jax.sharding.reshard(dh_, row3_sh), jax.sharding.reshard(dm_, head_sh)),
        )[1]
        return jax.sharding.reshard(tan, rep)

    def draw_jvp(seed):
        r = np.random.default_rng(178049 + seed)
        return (
            span_h, span_mat,
            jnp.asarray(r.normal(size=span_h.shape) * 0.25, jnp.bfloat16),
            jnp.asarray(r.normal(size=span_mat.shape) * 0.125, jnp.bfloat16),
            span_hl, span_lp, span_as,
        )

    for mode in ("default", "highest"):
        with jax.default_matmul_precision(mode):
            ref_span_val, (ref_span_dh, ref_span_dm) = span_vg(
                span_h, span_mat, None, None, span_tg, span_ids, span_hl, span_lp, span_as)
            _, (_, ref_span_dm_f32) = span_vg(
                span_h, span_mat.astype(jnp.float32), None, None,
                span_tg, span_ids, span_hl, span_lp, span_as)
            with jax.set_mesh(fsdp_mesh):
                sh_h = jax.sharding.reshard(span_h, row3_sh)
                sh_m = jax.sharding.reshard(span_mat, head_sh)
                sh_tg = jax.sharding.reshard(span_tg, conflict_2d)
                sh_ids = jax.sharding.reshard(span_ids, conflict_3d)
                sh_hl = jax.sharding.reshard(span_hl, conflict_3d)
                sh_lp = jax.sharding.reshard(span_lp, conflict_2d)
                sh_as = jax.sharding.reshard(span_as, conflict_2d)
                sh_span_val, (sh_span_dh, sh_span_dm) = jax.jit(span_vg)(
                    sh_h, sh_m, None, None, sh_tg, sh_ids, sh_hl, sh_lp, sh_as)
                assert_as_exact(sharded_jvp, dew_path(plain_jvp), draw_jvp,
                                f"bf16 selected ring jvp tied={tied} mode={mode}", seeds=8)
        np.testing.assert_array_equal(np.asarray(sh_span_val), np.asarray(ref_span_val))
        np.testing.assert_array_equal(np.asarray(sh_span_dh), np.asarray(ref_span_dh))
        np.testing.assert_array_equal(np.asarray(sh_span_dm), np.asarray(ref_span_dm))
        np.testing.assert_array_equal(
            np.asarray(sh_span_dm), np.asarray(ref_span_dm_f32.astype(jnp.bfloat16)))
    _check_multiblock_and_bf16_terms(tied, vocab, embed, rows, fsdp_mesh, head_spec, row3_spec, score)


def _check_multiblock_and_bf16_terms(
    tied: bool, vocab: int, embed: int, rows: int, fsdp_mesh, head_spec, row3_spec, score,
) -> None:
    """Row 17804: verify wide FP32 cotangent accumulation across MULTIPLE `SUPPORT_BLOCK` scan blocks,
    repeated-owner gathers in `support_log_probs`, and BF16 trainable `scale`/`bias` (as on
    `CausalTransformer(head_bias=True)` with `Dtypes.params='bfloat16'`) on both plain and Explicit FSDP."""
    import math

    from jax.sharding import NamedSharding, PartitionSpec as P

    import dew.objectives.lm.chunked as chunked_mod
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import support_log_probs

    seq4, half, shard_v = 4, embed // 2, vocab // 4
    row3_sh = NamedSharding(fsdp_mesh, row3_spec)
    head_sh = NamedSharding(fsdp_mesh, head_spec)
    row2_sh = NamedSharding(fsdp_mesh, P("fsdp", None))
    k3_sh = NamedSharding(fsdp_mesh, P("fsdp", None, None))
    vec_sh = NamedSharding(fsdp_mesh, P("fsdp"))
    # Opposing-sign `(64, 0.25, -64, 0.25)` across the 4 sequence positions (each its own scan block when
    # `SUPPORT_BLOCK=20`) AND across FSDP shards: any per-block or per-hop BF16 narrowing of `d_table`,
    # `d_scale`, `d_bias`, or `d_hidden` drops the `0.25` terms. Column `-1` gives `dot == 1.0` so `d_scale`
    # also carries the full opposing-sign sum across blocks.
    h_np = np.zeros((rows, seq4, embed), np.float32)
    h_np[:, :, :half] = 1.0
    h_np[:, :, -1] = 1.0
    mb_h = jnp.asarray(h_np, jnp.bfloat16)
    mat_np = np.zeros((vocab, embed), np.float32)
    for k_i, val in enumerate((64.0, 0.25, -64.0, 0.25)):
        mat_np[k_i * shard_v, half:-1] = val
    mat_np[:, -1] = 1.0
    mb_mat = jnp.asarray(mat_np if tied else mat_np.T, jnp.bfloat16)
    mb_sc = jnp.ones((vocab,), jnp.bfloat16)
    mb_bs = jnp.zeros((vocab,), jnp.bfloat16)
    mb_ids = jnp.broadcast_to(jnp.asarray([0, shard_v, 2 * shard_v, 3 * shard_v], jnp.int32),
                              (rows, seq4, 4))
    mb_tg = jnp.ones((rows, seq4), jnp.int32)
    mb_hl = jnp.full((rows, seq4, 4), -math.log(4.0), jnp.float32)
    mb_lp = jnp.full((rows, seq4), -2.0, jnp.float32)
    as_np = np.zeros((rows, seq4), np.float32)
    for t_i, val in enumerate((64.0, 0.25, -64.0, 0.25)):
        as_np[:, t_i] = val
    mb_as = jnp.asarray(as_np, jnp.float32)

    vg_all = jax.value_and_grad(score, argnums=(0, 1, 2, 3))

    def sup_loss(h, mat, sc, bs, tg, s_ids, s_cols):
        lp, _ = support_log_probs(
            h, OutputTable(mat, scale=sc, bias=bs, vocab_major=tied), tg, s_ids, s_cols, temperature=1.0)
        return jnp.sum(lp)

    vg_sup = jax.value_and_grad(sup_loss, argnums=(0, 1, 2, 3))
    # 4 candidates for owner token 0 split across 4 scan blocks (`block=1` with `SUPPORT_BLOCK=4`):
    # candidates `(0, shard_v, 2*shard_v, 3*shard_v)` carry opposing-sign `(64, 0.25, -64, 0.25)` rows in
    # `mb_mat`, testing repeated-owner `take_along_axis` hidden gradient AND multi-block `d_table`/`d_bias`.
    sup_ids = jnp.broadcast_to(jnp.asarray([0, shard_v, 2 * shard_v, 3 * shard_v], jnp.int32), (rows, 4))
    sup_cols = jnp.zeros((rows, 4), jnp.int32)
    sup_tg = jnp.zeros((rows, seq4), jnp.int32)

    orig_block = chunked_mod.SUPPORT_BLOCK
    try:
        chunked_mod.SUPPORT_BLOCK = rows * 5  # 1 sequence token per block -> 4 scan blocks
        with jax.default_matmul_precision("default"):
            _, (ref_dh_w, ref_dm_w, ref_ds_w, ref_db_w) = vg_all(
                mb_h.astype(jnp.float32), mb_mat.astype(jnp.float32),
                mb_sc.astype(jnp.float32), mb_bs.astype(jnp.float32),
                mb_tg, mb_ids, mb_hl, mb_lp, mb_as)
            _, (pl_dh, pl_dm, pl_ds, pl_db) = vg_all(
                mb_h, mb_mat, mb_sc, mb_bs, mb_tg, mb_ids, mb_hl, mb_lp, mb_as)
            with jax.set_mesh(fsdp_mesh):
                _, (sh_dh, sh_dm, sh_ds, sh_db) = jax.jit(vg_all)(
                    jax.sharding.reshard(mb_h, row3_sh), jax.sharding.reshard(mb_mat, head_sh),
                    jax.sharding.reshard(mb_sc, vec_sh), jax.sharding.reshard(mb_bs, vec_sh),
                    jax.sharding.reshard(mb_tg, row2_sh), jax.sharding.reshard(mb_ids, k3_sh),
                    jax.sharding.reshard(mb_hl, k3_sh), jax.sharding.reshard(mb_lp, row2_sh),
                    jax.sharding.reshard(mb_as, row2_sh))
            for got, ref_w in ((pl_dh, ref_dh_w), (pl_dm, ref_dm_w), (pl_ds, ref_ds_w), (pl_db, ref_db_w),
                               (sh_dh, ref_dh_w), (sh_dm, ref_dm_w), (sh_ds, ref_ds_w), (sh_db, ref_db_w)):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref_w.astype(jnp.bfloat16)))

            chunked_mod.SUPPORT_BLOCK = rows  # 1 candidate per block -> 4 scan blocks for owner token 0
            _, (sref_dh_w, sref_dm_w, sref_ds_w, sref_db_w) = vg_sup(
                mb_h.astype(jnp.float32), mb_mat.astype(jnp.float32),
                mb_sc.astype(jnp.float32), mb_bs.astype(jnp.float32), sup_tg, sup_ids, sup_cols)
            _, (spl_dh, spl_dm, spl_ds, spl_db) = vg_sup(
                mb_h, mb_mat, mb_sc, mb_bs, sup_tg, sup_ids, sup_cols)
            with jax.set_mesh(fsdp_mesh):
                _, (ssh_dh, ssh_dm, ssh_ds, ssh_db) = jax.jit(vg_sup)(
                    jax.sharding.reshard(mb_h, row3_sh), jax.sharding.reshard(mb_mat, head_sh),
                    jax.sharding.reshard(mb_sc, vec_sh), jax.sharding.reshard(mb_bs, vec_sh),
                    jax.sharding.reshard(sup_tg, row2_sh), jax.sharding.reshard(sup_ids, row2_sh),
                    jax.sharding.reshard(sup_cols, row2_sh))
            for got, ref_w in ((spl_dh, sref_dh_w), (spl_dm, sref_dm_w),
                               (spl_ds, sref_ds_w), (spl_db, sref_db_w),
                               (ssh_dh, sref_dh_w), (ssh_dm, sref_dm_w),
                               (ssh_ds, sref_ds_w), (ssh_db, sref_db_w)):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(ref_w.astype(jnp.bfloat16)))
    finally:
        chunked_mod.SUPPORT_BLOCK = orig_block


def _check_oprd_support_only_overlap(vocab: int, embed: int, rows: int) -> None:
    """Row 17804: verify OPRD with `states=P("data", None, None)`, support/teacher
    `P("data", None, "tensor")`, and tied vocab-sharded `table=P("tensor", None)` reduces `d_states`
    across the support-only `"tensor"` overlap axis and supports both reverse and forward-mode `jax.jvp`."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import dew_path

    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import oprd_surrogate_loss
    from dew.training import MeshSpec

    mesh = MeshSpec(tensor=2, explicit=("data", "tensor")).build(jax.devices()[:4])
    seq, k_sup = 4, 4
    rng = np.random.default_rng(178040)
    sup_ids = jnp.asarray(rng.integers(0, vocab, size=(rows, seq, k_sup)), jnp.int32)
    targets = sup_ids[:, :, 0]
    teacher_lp = jnp.asarray(rng.normal(size=(rows, seq, k_sup)) * 0.5 - 1.0, jnp.float32)
    ascent = jnp.asarray(rng.uniform(0.2, 1.0, size=(rows, seq)), jnp.float32)
    rep = NamedSharding(mesh, P())
    s_sh, t_sh = NamedSharding(mesh, P("data", None, None)), NamedSharding(mesh, P("tensor", None))
    k_sh, r2_sh = NamedSharding(mesh, P("data", None, "tensor")), NamedSharding(mesh, P("data", None))

    def oprd(h, mat, tg, ids, tlp, asc):
        return oprd_surrogate_loss(h, OutputTable(mat, vocab_major=True), tg, ids, tlp, asc,
                                   temperature=0.7)[0]

    vg = jax.value_and_grad(oprd, argnums=(0, 1))

    def unsharded(h, mat, dh, dm, tlp, asc):
        val, grads = vg(h, mat, targets, sup_ids, tlp, asc)
        _, tan = jax.jvp(lambda h_, m_: oprd(h_, m_, targets, sup_ids, tlp, asc), (h, mat), (dh, dm))
        return val, grads, tan

    def sharded(h, mat, dh, dm, tlp, asc):
        h_s, m_s = jax.sharding.reshard(h, s_sh), jax.sharding.reshard(mat, t_sh)
        tg_s, ids_s = jax.sharding.reshard(targets, r2_sh), jax.sharding.reshard(sup_ids, k_sh)
        tlp_s, asc_s = jax.sharding.reshard(tlp, k_sh), jax.sharding.reshard(asc, r2_sh)
        val, grads = vg(h_s, m_s, tg_s, ids_s, tlp_s, asc_s)
        _, tan = jax.jvp(
            lambda h_, m_: oprd(h_, m_, tg_s, ids_s, tlp_s, asc_s),
            (h_s, m_s), (jax.sharding.reshard(dh, s_sh), jax.sharding.reshard(dm, t_sh)))
        return (jax.sharding.reshard(val, rep),
                tuple(jax.sharding.reshard(g, rep) for g in grads),
                jax.sharding.reshard(tan, rep))

    def draw(seed):
        r = np.random.default_rng(178041 + seed)
        return (
            jnp.asarray(r.normal(size=(rows, seq, embed)) * 0.3, jnp.bfloat16),
            jnp.asarray(r.normal(size=(vocab, embed)) * 0.3, jnp.bfloat16),
            jnp.asarray(r.normal(size=(rows, seq, embed)) * 0.1, jnp.bfloat16),
            jnp.asarray(r.normal(size=(vocab, embed)) * 0.1, jnp.bfloat16),
            teacher_lp, ascent,
        )

    with jax.default_matmul_precision("default"), jax.set_mesh(mesh):
        assert_as_exact(sharded, dew_path(unsharded), draw, "bf16 oprd support-only overlap", seeds=8)

    _check_selected_barrier_and_softcap_rings(rng, rows, seq, embed, vocab, k_sup, targets, sup_ids, ascent)


def _check_selected_barrier_and_softcap_rings(
    rng, rows: int, seq: int, embed: int, vocab: int, k_sup: int, targets, sup_ids, ascent,
) -> None:
    """Rows 18850 & 18852: verify (1) both `support_sums` and `support_log_probs` fence `d_hidden` together
    with parameter cotangents through `optimization_barrier` (`with_gradients_formed`), and (2) softcapped
    BF16 Explicit FSDP `centered_score_loss` backward reuses assembled block residuals with one forward
    ring + one backward ring per block instead of rerunning `local_fwd`."""
    from jax.core import ShapedArray
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn import programs as dew_programs
    from dew.nn.protocols import OutputTable
    from dew.objectives.lm.chunked import centered_score_loss, support_log_probs
    from dew.training import MeshSpec

    fsdp_m = MeshSpec(fsdp=4, explicit=("fsdp",)).build(jax.devices()[:4])
    r3 = NamedSharding(fsdp_m, P("fsdp", None, None))
    r2 = NamedSharding(fsdp_m, P("fsdp", None))
    t_sh = NamedSharding(fsdp_m, P("fsdp", None))
    k3 = NamedSharding(fsdp_m, P("fsdp", None, None))
    s_vec = NamedSharding(fsdp_m, P("fsdp"))
    h_b = jnp.asarray(rng.normal(size=(rows, seq, embed)) * 0.2, jnp.bfloat16)
    m_b = jnp.asarray(rng.normal(size=(vocab, embed)) * 0.2, jnp.bfloat16)
    sc_b = jnp.ones((vocab,), jnp.bfloat16)
    bs_b = jnp.zeros((vocab,), jnp.bfloat16)
    hl_b = jnp.full((rows, seq, k_sup), -np.log(k_sup), jnp.float32)
    lp_b = jnp.full((rows, seq), -1.5, jnp.float32)

    def softcap_center(h, mat, sc, bs, tg, ids, hl, lp, asc):
        head = OutputTable(mat, scale=sc, bias=bs, softcap=30.0, vocab_major=True)
        return centered_score_loss(h, head, tg, ids, hl, lp, asc, temperature=0.8)[0]

    def replay_fn(h, mat, tg, s_ids, s_cols):
        head = OutputTable(mat, vocab_major=True)
        return jnp.sum(support_log_probs(h, head, tg, s_ids, s_cols, temperature=0.8)[0])

    s_cols = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (rows, seq))
    s_ids = targets
    with jax.default_matmul_precision("default"), jax.set_mesh(fsdp_m):
        sh_args = (jax.sharding.reshard(h_b, r3), jax.sharding.reshard(m_b, t_sh),
                   jax.sharding.reshard(sc_b, s_vec), jax.sharding.reshard(bs_b, s_vec),
                   jax.sharding.reshard(targets, r2), jax.sharding.reshard(sup_ids, k3),
                   jax.sharding.reshard(hl_b, k3), jax.sharding.reshard(lp_b, r2),
                   jax.sharding.reshard(ascent, r2))
        j_center = jax.make_jaxpr(jax.grad(softcap_center, argnums=(0, 1, 2, 3)))(*sh_args)
        j_replay = jax.make_jaxpr(jax.grad(replay_fn, argnums=(0, 1)))(
            sh_args[0], sh_args[1], sh_args[4], jax.sharding.reshard(s_ids, r2),
            jax.sharding.reshard(s_cols, r2))
        for label, jx in (("support_sums", j_center), ("support_log_probs", j_replay)):
            barriers = [
                {tuple(v.aval.shape) for v in eqn.outvars if isinstance(v.aval, ShapedArray)}
                for eqn in dew_programs.equations(jx.jaxpr)
                if eqn.primitive.name == "optimization_barrier"
            ]
            assert any((rows, seq, embed) in shapes and (vocab, embed) in shapes for shapes in barriers), (
                label, barriers)
        sh_g = jax.jit(jax.grad(softcap_center, argnums=(0, 1, 2, 3)))(*sh_args)
    ref_g = jax.jit(jax.grad(softcap_center, argnums=(0, 1, 2, 3)))(
        h_b, m_b, sc_b, bs_b, targets, sup_ids, hl_b, lp_b, ascent)
    for got, want in zip(sh_g, ref_g, strict=True):
        g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
        assert_rows_near(g.reshape(-1, g.shape[-1]), w.reshape(-1, w.shape[-1]),
                         "softcapped Explicit FSDP selected-head gradient", scaled=1e-2)


def _check_sm103_selected_head_hlo(tied: bool, head_axes: tuple[str, ...], score) -> None:
    """Row 17804: verify Blackwell `8x B300` (`sm103`) compiled forward+backward HLO communication and
    memory bounds on `DEFAULT_RULES` Explicit FSDP for both centering (`centered_score_loss`, ring route)
    and top-k=50 support replay (`support_log_probs`, gather-once route based on expanded payload)."""
    import math

    from jax.sharding import NamedSharding

    from dew.mesh import DEFAULT_RULES, logical_spec
    from dew.nn.kernels.generation import assumed
    from dew.objectives.lm.chunked import OutputTable, support_log_probs
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec
    from dew.training.ahead import compile_only_gpus
    from dew.training.memory import compiled_memory

    sm103_mesh = MeshSpec(fsdp=8, explicit=("fsdp",)).build(compile_only_gpus("sm103", 8))
    b_v, b_d, b_rows, b_seq, b_k = 65536, 1024, 8, 256, 4
    b_head_spec = logical_spec(head_axes, (b_v, b_d) if tied else (b_d, b_v),
                               rules=DEFAULT_RULES, mesh=sm103_mesh)
    b_row3 = logical_spec(("activation_batch", None, None), (b_rows, b_seq, b_d),
                          rules=DEFAULT_RULES, mesh=sm103_mesh)
    b_row2 = logical_spec(("activation_batch", None), (b_rows, b_seq),
                          rules=DEFAULT_RULES, mesh=sm103_mesh)
    b_args = (
        jax.ShapeDtypeStruct((b_rows, b_seq, b_d), jnp.bfloat16, sharding=NamedSharding(sm103_mesh, b_row3)),
        jax.ShapeDtypeStruct((b_v, b_d) if tied else (b_d, b_v), jnp.bfloat16,
                             sharding=NamedSharding(sm103_mesh, b_head_spec)),
        None, None,
        jax.ShapeDtypeStruct((b_rows, b_seq), jnp.int32, sharding=NamedSharding(sm103_mesh, b_row2)),
        jax.ShapeDtypeStruct((b_rows, b_seq, b_k), jnp.int32, sharding=NamedSharding(sm103_mesh, b_row3)),
        jax.ShapeDtypeStruct((b_rows, b_seq, b_k), jnp.float32, sharding=NamedSharding(sm103_mesh, b_row3)),
        jax.ShapeDtypeStruct((b_rows, b_seq), jnp.float32, sharding=NamedSharding(sm103_mesh, b_row2)),
        jax.ShapeDtypeStruct((b_rows, b_seq), jnp.float32, sharding=NamedSharding(sm103_mesh, b_row2)),
    )
    coll_ops = ("collective-permute", "all-gather", "all-reduce", "reduce-scatter", "all-to-all")

    def total_coll(insts) -> float:
        return sum(math.prod(inst.dims) * (2 if inst.element == "bf16" else 4) * inst.runs
                   for inst in insts.values() if inst.op in coll_ops)

    with assumed("sm103"), jax.set_mesh(sm103_mesh):
        compiled_sm103 = jax.jit(jax.value_and_grad(score, argnums=(0, 1))).lower(*b_args).compile()
    insts = hlo_instructions(compiled_sm103)
    sm103_table_gathers = [inst for inst in insts.values()
                           if inst.op == "all-gather" and b_v in inst.dims and b_d in inst.dims]
    assert not sm103_table_gathers, sm103_table_gathers
    table_bytes = b_v * b_d * 2
    mem = compiled_memory(compiled_sm103)
    assert mem is not None and mem.temp < table_bytes, (mem, table_bytes)
    assert total_coll(insts) < 2 * table_bytes, (total_coll(insts), table_bytes)

    # Top-k=50 support log-probs (`support_log_probs`): expanded `[B, S*50, D]` payload exceeds single-gather
    # cost, so `_selected_scoring` selects gather-once outside the block map instead of blind ring traffic.
    kept_support = b_seq * 50

    def support_fn(h, mat, tg, s_ids, s_cols):
        lp, _ = support_log_probs(h, OutputTable(mat, vocab_major=tied), tg, s_ids, s_cols, temperature=1.0)
        return jnp.sum(lp)

    support_args = (
        b_args[0], b_args[1], b_args[4],
        jax.ShapeDtypeStruct((b_rows, kept_support), jnp.int32, sharding=NamedSharding(sm103_mesh, b_row2)),
        jax.ShapeDtypeStruct((b_rows, kept_support), jnp.int32, sharding=NamedSharding(sm103_mesh, b_row2)),
    )
    with assumed("sm103"), jax.set_mesh(sm103_mesh):
        compiled_support = jax.jit(
            jax.value_and_grad(support_fn, argnums=(0, 1))).lower(*support_args).compile()
    support_insts = hlo_instructions(compiled_support)
    assert not [inst for inst in support_insts.values() if inst.op == "collective-permute"], support_insts
    assert total_coll(support_insts) < 2 * table_bytes, (total_coll(support_insts), table_bytes)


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


def test_a_packed_batch_adds_a_callers_shaping_to_each_calls_reward():
    """`pack`'s `shaping`, a caller's own addition to each call's reward by session, reaches the advantages it
    packs as `advantages` reads it: two sessions of a group rewarded alike hold none without it, and with one
    penalized, its sampled ids hold less than its peer's."""
    from dew.objectives.rl.sessions import (
        ADVANTAGES_KEY,
        SESSION_INDEX_KEY,
        Call,
        Session,
        Status,
        advantages,
        pack,
    )

    sessions = [Session("t", "g", 0, index, (Call((1, 2), (5, index), (-0.5, -0.5), "stop", 0),),
                        Status.COMPLETED, 1.0) for index in range(2)]
    shaping = {0: [-0.5]}
    plain, shaped = pack(sessions, 8, rows=2), pack(sessions, 8, rows=2, shaping=shaping)
    sampled = np.asarray(shaped[RESPONSE_MASK_KEY]) != 0
    held = np.asarray(shaped[ADVANTAGES_KEY])[sampled]
    given = [float(values[0]) for values in advantages(sessions, shaping=shaping)]
    assert given[0] < 0 < given[1] and not np.any(np.asarray(plain[ADVANTAGES_KEY]))
    np.testing.assert_array_equal(held, np.asarray(given, np.float32)[
        np.asarray(shaped[SESSION_INDEX_KEY])[sampled]])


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
    from dew.training import Layout, Trainer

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
        _check_device_step_transaction_and_cooldown(
            padded_model, valid, headless, rows, run_pipeline, AssembleHeads, CorruptHeads,
            CorruptWhenFlagged)


def _check_device_step_transaction_and_cooldown(
    padded_model, valid: dict, headless: dict, rows: int, run_pipeline,
    assemble_cls, corrupt_cls, corrupt_flagged_cls,
) -> None:
    """Rows 18804, 19195: valid centered GRPO + DeviceStep fit steps cleanly, keeps `aux` clean of internal
    keys, rejects corrupt batches BEFORE transaction effects (weights, optimizer, step, microstep untouched),
    and surfaces at the existing interval boundary (including `log_every > 1` and `Cooldowns`)."""
    import optax
    from recording import RecordingTracker

    from dew.training import Cooldowns, Layout, Trainer

    valid_done = run_pipeline(headless, assemble_cls(), steps=3, log_every=3)
    assert int(valid_done.step) == 3

    # Direct compiled step rejects before any parameter/clock update and reports typed `committed.admitted`.
    bad_trainer = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                          key=jax.random.key(0), advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    bad_trainer.phase_passes.read(((corrupt_cls("oob_vocab"),),))
    bad_state, _, _ = bad_trainer.place()
    before_step, before_microstep = int(bad_state.step), int(bad_state.microstep)
    before_params = jax.tree.map(np.asarray, bad_state.variables["params"])
    compiled_bad = bad_trainer.compile(bad_state, valid)
    after_state, _, bad_aux, _, accepted, committed = compiled_bad(bad_state, valid)
    assert committed is not None and committed.admitted is not None
    assert not bool(committed.admitted) and not bool(accepted)
    assert int(after_state.step) == before_step
    assert int(after_state.microstep) == before_microstep
    assert "__dew_batch_admitted__" not in bad_aux
    for before, after in zip(jax.tree.leaves(before_params),
                             jax.tree.leaves(after_state.variables["params"]), strict=True):
        np.testing.assert_array_equal(before, np.asarray(after))
    _check_split_and_separate_commit_admission(padded_model, valid, rows, corrupt_flagged_cls)

    # Non-logged NaN corruption still surfaces ValueError (admission precedence over non-finite).
    with pytest.raises(ValueError):
        run_pipeline(valid, corrupt_cls("nan"), steps=3, log_every=3)

    flags = np.concatenate([np.zeros(rows, np.int32), np.ones(rows, np.int32)], axis=0)
    val = {"val": {PROMPT_KEY: np.asarray(valid[IDS_KEY]), LENGTH_KEY: np.full((rows,), 4, np.int32)}}
    tracker = RecordingTracker()
    with pytest.raises(ValueError):
        run_pipeline(valid, corrupt_flagged_cls(), cooldowns=Cooldowns(at=(1,), length=1),
                     extra_columns={"corrupt_step": flags}, steps=2, validation=val,
                     tracker=tracker, log_every=1)
    assert any(step == 1 for step, _ in tracker.scalars), tracker.scalars
    assert not any(name.startswith("cooldown/") for _, scalars in tracker.scalars
                   for name in scalars), tracker.scalars

    # Row 19092: rejected DeviceStep raises before externally visible boundary work (`Observe.at`)
    # even when `log_every=100` and no checkpointer is configured.
    from dew.data import Memory
    from dew.data.pipeline import Pipeline
    from dew.training.observe import Observe

    observed: list[int] = []
    cols = {k: np.concatenate([np.asarray(v), np.asarray(v)], axis=0) for k, v in valid.items()}
    obs_chain = Pipeline(Memory(cols)).repeat().batch(rows).map(corrupt_cls("oob_vocab"))
    obs_tr = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                     key=jax.random.key(0), advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    with pytest.raises(ValueError):
        obs_tr.fit(obs_chain, steps=2, log_every=100, eval_every=100,
                   observe=Observe(1, lambda st: observed.append(int(st.step))))
    assert observed == [], observed


def _check_split_and_separate_commit_admission(
    padded_model, valid: dict, rows: int, corrupt_flagged_cls,
) -> None:
    """Row 18804: verify (1) single-pass whole-step `prepare` companion and atomic rollback on `split=2`
    (corrupting only part 1) for BOTH device-resident and host-mastered `Layout(host=('variables',))` runners;
    (2) gating of the separate `commit_window` executable on `accumulation=2, split=1` SGD and exact
    occupancy recovery when a valid replacement batch retries after rejection."""
    import optax

    from dew.training import Layout, MeshSpec, Trainer

    split_batch = {k: np.asarray(v) for k, v in valid.items()} | {
        "corrupt_step": np.arange(rows, dtype=np.int32) % 2}
    one_device = MeshSpec().build(jax.devices()[:1])

    for host_fields in ((), ("variables",)):
        # Count Python invocations of `DeviceStep.__call__` while tracing: `split=2` transforms each part
        # once inside the shared preparation program rather than `N^2` times inside per-part programs.
        trace_calls = 0

        class _CountedCorrupt(corrupt_flagged_cls):
            def __call__(self, batch):
                nonlocal trace_calls
                trace_calls += 1
                return super().__call__(batch)

        split_trainer = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                                mesh=one_device, key=jax.random.key(0), split=2,
                                advanced=TrainerAdvanced(layout=Layout(min_shard=1, host=host_fields)))
        split_trainer.phase_passes.read(((_CountedCorrupt(),),))
        split_state, _, _ = split_trainer.place()
        sp_step, sp_micro = int(split_state.step), int(split_state.microstep)
        sp_params = jax.tree.map(np.asarray, split_state.variables["params"])
        compiled_split = split_trainer.compile(split_state, split_batch)
        assert trace_calls > 0
        if not host_fields:
            assert split_trainer._compiled is not None and split_trainer._compiled.planned.prepare is not None
            # Step program receives prepared microbatches directly: it must never invoke `DeviceStep` again.
            calls_before_step = trace_calls
            sp_after, _, _, _, sp_acc, sp_comm = compiled_split(split_state, split_batch)
            assert trace_calls == calls_before_step
        else:
            sp_after, _, _, _, sp_acc, sp_comm = compiled_split(split_state, split_batch)
        assert sp_comm is not None and sp_comm.admitted is not None
        assert not bool(sp_comm.admitted) and not bool(sp_acc)
        assert int(sp_after.step) == sp_step and int(sp_after.microstep) == sp_micro
        assert sp_after.accumulation is None or int(sp_after.accumulation.fill) == 0
        for before, after in zip(jax.tree.leaves(sp_params),
                                 jax.tree.leaves(sp_after.variables["params"]), strict=True):
            np.testing.assert_array_equal(before, np.asarray(after))

    acc_trainer = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                          mesh=one_device, key=jax.random.key(0), accumulation=2,
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    acc_trainer.phase_passes.read(((corrupt_flagged_cls(),),))
    acc_state, _, _ = acc_trainer.place()
    nonzero_adv = np.ones_like(np.asarray(valid[ADVANTAGES_KEY]))
    good_part = {k: np.asarray(v) for k, v in valid.items()} | {
        ADVANTAGES_KEY: nonzero_adv, "corrupt_step": np.zeros(rows, np.int32)}
    bad_part = {k: np.asarray(v) for k, v in valid.items()} | {
        ADVANTAGES_KEY: nonzero_adv, "corrupt_step": np.ones(rows, np.int32)}
    compiled_acc = acc_trainer.compile(acc_state, good_part)
    acc_s1, _, _, _, acc_ok1, acc_c1 = compiled_acc(acc_state, good_part)
    assert acc_c1 is not None and acc_c1.admitted is not None and bool(acc_c1.admitted) and bool(acc_ok1)
    assert acc_s1.accumulation is not None and int(acc_s1.accumulation.fill) == 1
    p_after_1 = jax.tree.map(np.asarray, acc_s1.variables["params"])
    s1_step, s1_micro = int(acc_s1.step), int(acc_s1.microstep)
    acc_s2, _, _, _, _, acc_c2 = compiled_acc(acc_s1, bad_part)
    assert acc_c2 is not None and acc_c2.admitted is not None and not bool(acc_c2.admitted)
    assert int(acc_s2.step) == s1_step and int(acc_s2.microstep) == s1_micro
    assert acc_s2.accumulation is not None and int(acc_s2.accumulation.fill) == 1
    for before, after in zip(jax.tree.leaves(p_after_1),
                             jax.tree.leaves(acc_s2.variables["params"]), strict=True):
        np.testing.assert_array_equal(before, np.asarray(after))
    # Retrying with a valid replacement closing batch on the same compiled step keeps WindowCount aligned
    # with the preserved device occupancy (fill=1 -> fill=2 -> separate commit resets fill to 0).
    acc_s3, _, _, _, acc_ok3, acc_c3 = compiled_acc(acc_s2, good_part)
    assert acc_c3 is not None and acc_c3.admitted is not None and bool(acc_c3.admitted) and bool(acc_ok3)
    assert int(acc_c3.count) == 1 and int(acc_s3.step) == s1_step + 1
    assert acc_s3.accumulation is not None and int(acc_s3.accumulation.fill) == 0
    assert any(not np.array_equal(before, np.asarray(after))
               for before, after in zip(jax.tree.leaves(p_after_1),
                                        jax.tree.leaves(acc_s3.variables["params"]), strict=True))
    _check_split_inventory_and_compile_admission(padded_model, valid, rows, corrupt_flagged_cls)


def _check_split_inventory_and_compile_admission(
    padded_model, valid: dict, rows: int, corrupt_flagged_cls,
) -> None:
    """Rows 18940, 18942, 18945, 18946, 17832: verify (1) separate commit with device admission performs
    zero `WindowCount.read` host D2H syncs; (2) `Candidate.prepared_live` charges sibling prepared
    microbatches on `step` without double-counting on `prepare`; (3) `step_reads` includes raw keys read
    only by `prepare`; (4) shared objective across host-mastered `split=2` and `split=4` trainers does not
    collide in `host_prepare` cache; (5) `Trainer.compile` and its returned step share concrete GRPO
    score-centering admission without host reads on abstract batches."""
    import optax

    from dew.distributed.batches import batch_signature
    from dew.state import WindowCount
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.distributed import step_reads

    one_device = MeshSpec().build(jax.devices()[:1])
    nonzero_adv = np.ones_like(np.asarray(valid[ADVANTAGES_KEY]))
    good_part = {k: np.asarray(v) for k, v in valid.items()} | {
        ADVANTAGES_KEY: nonzero_adv, "corrupt_step": np.zeros(rows, np.int32)}
    bad_part = {k: np.asarray(v) for k, v in valid.items()} | {
        ADVANTAGES_KEY: nonzero_adv, "corrupt_step": np.ones(rows, np.int32)}

    # 1. Row 18940: device-gated separate commit never calls `WindowCount.read` (zero per-step host syncs).
    read_calls = 0
    real_wc_read = WindowCount.read

    def spy_wc_read(self, acc):
        nonlocal read_calls
        read_calls += 1
        return real_wc_read(self, acc)

    acc_tr = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                     mesh=one_device, key=jax.random.key(0), accumulation=2,
                     advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    acc_tr.phase_passes.read(((corrupt_flagged_cls(),),))
    acc_st, _, _ = acc_tr.place()
    step_acc = acc_tr.compile(acc_st, good_part)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(WindowCount, "read", spy_wc_read)
        acc_st, *_ = step_acc(acc_st, good_part)
        acc_st, *_ = step_acc(acc_st, bad_part)
        acc_st, _, _, _, _, comm = step_acc(acc_st, good_part)
    assert read_calls == 0 and comm is not None and int(comm.count) == 1, (read_calls, comm)

    # 2. Rows 18942 & 18946: sibling prepared microbatch live bytes + prepare-only raw key in `step_reads`.
    sp_tr = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                    mesh=one_device, key=jax.random.key(0), split=2,
                    advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    sp_tr.phase_passes.read(((corrupt_flagged_cls(),),))
    sp_st, _, _ = sp_tr.place()
    sp_tr.compile(sp_st, good_part)
    assert sp_tr._compiled is not None and sp_tr._compiled.planned is not None
    planned = sp_tr._compiled.planned
    assert planned.candidate.prepared_live > 0 and planned.prepare is not None
    sig = batch_signature(good_part)
    keys_order = list(sig[0].unflatten(range(sig[0].num_leaves)).keys())
    with_prep = step_reads(planned.executable, sig, prepare=planned.prepare.executable)
    assert with_prep[keys_order.index("corrupt_step")] is True

    # 3. Row 18945: shared objective across host-mastered `split=2` and `split=4` does not collide.
    shared_obj = GRPOObjective(padded_model, 7, score_centering=True)
    rows4 = {k: np.concatenate([np.asarray(v), np.asarray(v)], axis=0) for k, v in good_part.items()}
    for split_n, batch_n in ((2, good_part), (4, rows4)):
        h_tr = Trainer(shared_obj, optax.sgd(0.1), mesh=one_device, key=jax.random.key(0), split=split_n,
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1, host=("variables",))))
        h_tr.phase_passes.read(((corrupt_flagged_cls(),),))
        h_st, _, _ = h_tr.place()
        h_step = h_tr.compile(h_st, batch_n)
        _, _, _, _, h_ok, h_comm = h_step(h_st, batch_n)
        assert h_comm is not None and bool(h_comm.admitted) and bool(h_ok)

    # 4. Row 17832: `Trainer.compile` and its returned step reject headless sampled calls on concrete
    #    batches while abstract compilation performs zero host reads.
    plain_tr = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                       mesh=one_device, key=jax.random.key(0),
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    plain_st, _, _ = plain_tr.place()
    plain_good = {k: np.asarray(v) for k, v in valid.items()}
    plain_bad = {**plain_good, HEAD_IDS_KEY: np.full_like(plain_good[HEAD_IDS_KEY], -1)}
    with pytest.raises(ValueError):
        plain_tr.compile(plain_st, plain_bad)
    compiled_plain = plain_tr.compile(plain_st, plain_good)
    with pytest.raises(ValueError):
        compiled_plain(plain_st, plain_bad)
    abs_batch = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), plain_good)
    plain_tr.compile(plain_st, abs_batch)
    _check_sampled_resumed_and_commit_inventory(padded_model, good_part, rows, corrupt_flagged_cls)


def _check_sampled_resumed_and_commit_inventory(
    padded_model, good_part: dict, rows: int, corrupt_flagged_cls,
) -> None:
    """Rows 18940, 18942: verify (1) ordinary `accumulation=2` separate-commit keeps `WindowCount` in sync
    across interleaved sampled and unsampled executions; (2) device-gated `split=2, accumulation=2` starting
    from a partially filled window (`fill=3`) closes mid-step on part 0 without overflowing;
    (3) `Planned.fits` charges `prepared_live` on `commit` and `(held, 0)` on `prepare`."""
    import dataclasses

    import optax

    from dew.training import Inspection, Layout, MeshSpec, Trainer, planning as planning_mod

    one_device = MeshSpec().build(jax.devices()[:1])
    plain_batch = {k: v for k, v in good_part.items() if k != "corrupt_step"}
    # 1. Interleaved sampled/ordinary steps on ordinary SGD `accumulation=2` with Inspection.
    insp_tr = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                      mesh=one_device, key=jax.random.key(0), accumulation=2,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1), inspection=Inspection(every=2)))
    insp_st, _, _ = insp_tr.place()
    step_insp = insp_tr.compile(insp_st, plain_batch)
    assert insp_tr._compiled is not None and insp_tr._compiled.planned is not None
    assert insp_tr._compiled.planned.commit is not None and insp_tr._compiled.planned.sampled is not None
    # Step 1 sampled (0 -> 1), Step 2 ordinary (1 -> 2 -> commit -> 0), Step 3 ordinary (0 -> 1),
    # Step 4 sampled (1 -> 2 -> internal commit -> 0), Step 5 ordinary (0 -> 1, no premature commit).
    insp_st, _, _, _, _, c1 = step_insp(insp_st, plain_batch, sampled=True)
    assert c1 is not None and int(c1.count) == 0 and int(insp_st.accumulation.fill) == 1
    insp_st, _, _, _, _, c2 = step_insp(insp_st, plain_batch, sampled=False)
    assert c2 is not None and int(c2.count) == 1 and int(insp_st.accumulation.fill) == 0
    insp_st, _, _, _, _, c3 = step_insp(insp_st, plain_batch, sampled=False)
    assert c3 is not None and int(c3.count) == 0 and int(insp_st.accumulation.fill) == 1
    insp_st, _, _, _, _, c4 = step_insp(insp_st, plain_batch, sampled=True)
    assert c4 is not None and int(c4.count) == 1 and int(insp_st.accumulation.fill) == 0
    insp_st, _, _, _, _, c5 = step_insp(insp_st, plain_batch, sampled=False)
    assert c5 is not None and int(c5.count) == 0 and int(insp_st.accumulation.fill) == 1

    # 2. Device-gated `split=2, accumulation=2` (`window_size=4`) resumed at `fill=3` closes on part 0
    #    and leaves part 1 at `fill=1` (never overflowing past `window_size`).
    mid_tr = Trainer(GRPOObjective(padded_model, 7, score_centering=True), optax.sgd(0.1),
                     mesh=one_device, key=jax.random.key(0), split=2, accumulation=2,
                     advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    mid_tr.phase_passes.read(((corrupt_flagged_cls(),),))
    mid_st, _, _ = mid_tr.place()
    mid_step = mid_tr.compile(mid_st, good_part)
    mid_planned = mid_tr._compiled.planned
    assert mid_planned is not None and mid_planned.prepare is not None and mid_planned.commit is not None
    # Verify shared `Planned.fits` charges `prepared_live` on `commit` and `(held, 0)` on `prepare`.
    seen_fits: dict[int, tuple[int, int]] = {}
    real_step_fits = planning_mod.step_fits

    def spy_sf(exe, mesh, held=0, built=0, *, placed=True):
        seen_fits[id(exe)] = (held, built)
        return real_step_fits(exe, mesh, held, built, placed=placed)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(planning_mod, "step_fits", spy_sf)
        mid_planned.fits(one_device, 1000, 200)
    assert seen_fits[id(mid_planned.commit.executable)] == (1000 + mid_planned.candidate.prepared_live, 200)
    assert seen_fits[id(mid_planned.prepare.executable)] == (1000, 0)

    mid_st, *_ = mid_step(mid_st, good_part)  # fill 0 -> 2
    assert mid_st.accumulation is not None and int(mid_st.accumulation.fill) == 2
    resumed_acc = dataclasses.replace(
        mid_st.accumulation, fill=jnp.asarray(3, mid_st.accumulation.fill.dtype))
    mid_st = dataclasses.replace(mid_st, accumulation=resumed_acc)
    # part 0: fill 3 -> 4 -> commit -> 0; part 1: fill 0 -> 1.
    mid_st, _, _, _, _, mid_comm = mid_step(mid_st, good_part)
    assert mid_comm is not None and int(mid_comm.count) == 1, mid_comm
    assert mid_st.accumulation is not None and int(mid_st.accumulation.fill) == 1, mid_st.accumulation.fill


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
