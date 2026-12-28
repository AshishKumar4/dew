"""GRPO: the rollouts a run draws and packs, its step's loss against its formula written out over the policy's
full logits (verl 0.9's `compute_policy_loss_vanilla` at `clip_ratio` 0.2 and `clip_ratio_c` 3.0, and its k3
KL), a head read at a few columns a token over a mesh, and what a run centering its scores admits."""

import contextlib
import dataclasses
import functools
import itertools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from bank_support import identical
from episode_support import build_ppo
from flax import linen as nn
from jax.core import Tracer
from jax.sharding import NamedSharding, PartitionSpec as P
from learning_gate import assert_learns
from model_support import TINY_DECODER
from recording import RecordingTracker
from reference_error import assert_as_exact, assert_computes_the_oracle, assert_rows_near, dew_path
from rl_support import TinyHead, assert_filled_batch_invariants
from scenario_contract import held_out_measures
from steady_state import steady_state
from test_scenario_learning import LOW, counted

from dew import _coordination
from dew.batch import LOOP_PASSES, VALID_ROWS
from dew.data import Loading, Memory, presets, prompts
from dew.data.compile import compile
from dew.data.dataset import FilledBatch, Loader, replayed
from dew.data.pipeline import DeviceStep, Pipeline
from dew.data.prompts import INFO_KEY, LENGTH_KEY, PROMPT_KEY, SOURCE_KEY, TRUTH_KEY, _utf8
from dew.data.text import tokenizer_for
from dew.distributed.batches import batch_signature
from dew.inputs.spec import Field
from dew.nn import inputs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.blocks import TokenTable
from dew.nn.kernels.generation import assumed, compile_only_gpus
from dew.nn.progress import Progress
from dew.nn.protocols import OutputTable
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective, chunked
from dew.objectives.lm.chunked import (
    centered_score_loss,
    logits_centered_score_loss,
    logits_oprd_surrogate_loss,
    logits_support_log_probs,
    oprd_surrogate_loss,
    support_log_probs,
)
from dew.objectives.rl import GRPOObjective, PPOObjective, RolloutScheduler, ValueHead, pack
from dew.objectives.rl.ppo import RETURNS_KEY
from dew.objectives.rl.scheduler import Synchronous, scored_rows
from dew.objectives.rl.sessions import (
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
    ROUTED_EXPERTS_KEY,
    ROUTED_KEY,
    SEGMENT_IDS_KEY,
    SESSION_INDEX_KEY,
    SUPPORT_KEY,
    TEACHER_LOG_PROBS_KEY,
    TOKEN_REWARDS_KEY,
    Call,
    Session,
    Status,
    advantages,
    centered_heads_valid,
)
from dew.sampling import Sampling
from dew.state import WindowCount
from dew.telemetry.compiles import executable_only
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import (
    Cooldowns,
    Inspection,
    Layout,
    MeshSpec,
    Observe,
    Trainer,
    TrainerAdvanced,
    planning,
    trainer as trainer_module,
)
from dew.training.distributed import step_reads
from dew.training.memory import compiled_memory
from dew.training.phase_passes import SampledPasses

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


CHAT = str(Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-chat")
TEXTS = [{"prompt": "hi", "data_source": "rule", "ground_truth": "a"}] * 8
ONE_SHARD = Layout(min_shard=1, tolerance=1.0)


def chat_vocab() -> int:
    return tokenizer_for(CHAT).vocab_size


def chat_prompts():
    return Memory(TEXTS).filter_map(prompts.encode(CHAT, max_prompt_len=8)).batch(8)


def trainer_of(objective, rollout=None, *, rate=0.1, mesh=None, split="auto", accumulation=1,
               layout=ONE_SHARD, **advanced) -> Trainer:
    return Trainer(objective, optax.sgd(rate), key=jax.random.key(0), split=split, accumulation=accumulation,
                   mesh=MeshSpec() if mesh is None else mesh,
                   advanced=TrainerAdvanced(layout=layout, rollout=rollout, **advanced))


def rewarded(objective, scheduler=RolloutScheduler, **sampling) -> RolloutScheduler:
    """Groups of two completions of 4 tokens, each rewarded by its length."""
    return scheduler.sampled(objective, lambda text, record: float(len(text)), groups=2, max_new_tokens=4,
                             sampling=Sampling(**{"temperature": 1.0, **sampling}))


def scored_as(objective, state, packed, **subtree) -> np.ndarray:
    """`packed`'s rows' likelihoods under `state`'s weights at the progress `objective`'s loss reads."""
    return scored_rows(objective, state.variables, packed, Progress(state.updates), **subtree)


def test_a_rollout_run_drawing_its_pass_count_draws_each_batch_at_its_steps_count():
    """A GRPO run of a looped policy drawing its pass count (`TrainerAdvanced(sampled_passes=)`) draws each
    step's batch at the run's count at that step, every row of it (`LOOP_PASSES`; row 17291), its sampled ids
    holding the likelihoods the policy scores them at that count and not at every pass (row 17697); a later
    fit through the same scheduler that draws no count draws its batches at every pass."""
    model = CausalTransformer(vocab_size=chat_vocab(), **{**TINY_DECODER, "num_layers": 2}, dtype="float32",
                              loop=Loop(3, step_norm=False))
    objective = GRPOObjective(model, 8 + 4 - 1)
    drawn = []

    class Recorded(RolloutScheduler):
        def __call__(self, state, batch, key, further=None, *, objective):
            assert isinstance(objective, GRPOObjective)
            packed = super().__call__(state, batch, key, further, objective=objective)
            response = np.asarray(packed[RESPONSE_MASK_KEY]) != 0
            every = {name: value for name, value in packed.items() if name != LOOP_PASSES}
            drawn.append((packed.get(LOOP_PASSES), *(np.asarray(held, np.float32)[response] for held in (
                packed[BEHAVIOR_LOG_PROBS_KEY], objective.packed_log_probs(state.variables, packed),
                objective.packed_log_probs(state.variables, every)))))
            return packed

    rollout, sampled = rewarded(objective, Recorded), SampledPasses(2.0, 0.5, 3)
    trainer = trainer_of(objective, rollout, sampled_passes=sampled)
    trainer.fit(chat_prompts(), steps=3)
    words = tuple(int(word) for word in np.asarray(jax.random.key_data(trainer.key)).ravel())
    expected = [sampled.count(words, step) for step in range(3)]
    assert [set(np.unique(counts)) for counts, *_ in drawn] == [{count} for count in expected]
    assert min(expected) < 3, expected
    for count, (_, recorded, at_count, every) in zip(expected, drawn, strict=True):
        assert_rows_near(recorded, at_count, f"{count} passes' draws", scaled=1e-4)
        if count < 3:
            with pytest.raises(AssertionError):
                assert_rows_near(recorded, every, f"{count} passes' draws at every pass", scaled=1e-4)
    trainer_of(objective, rollout).fit(chat_prompts(), steps=1)
    assert len(drawn) == 4 and drawn[-1][0] is None


def test_a_prompt_dataset_trains_as_the_prompt_config_does():
    """`Trainer.fit` compiles a Dataset with the objective's own stages. GRPO adds none, so one rollout step
    over `prompts.encode` rows moves the policy exactly as one over the same prompts through the preset."""
    def trained(data):
        objective = GRPOObjective(TinyHead(vocab_size=chat_vocab()), 8 + 4 - 1)
        return trainer_of(objective, rewarded(objective)).fit(data, steps=1).variables

    identical(trained(chat_prompts()),
              trained(compile(Memory(TEXTS).pipe(presets.prompts, CHAT, max_prompt_len=8, batch=8),
                              read="memory", loading=Loading(workers=0))))


def tiny_rollout(log=None):
    """A tiny policy, its state, a scheduler of its groups of two, and `batch(offset, rows)` of prompts."""
    objective = GRPOObjective(TinyHead(vocab_size=VOCAB), PROMPT_WIDTH + RESPONSE_WIDTH - 1, beta=0.01)
    state = SimpleNamespace(variables=nn.unbox(objective.init(jax.random.key(0))), step=0, updates=0)
    rollout = RolloutScheduler.sampled(
        objective, lambda text, record: float(len(text) % 3), groups=2, max_new_tokens=RESPONSE_WIDTH,
        sampling=Sampling(temperature=1.0), log=log)

    def batch(offset: int, rows=(0, 1)):
        ids = np.arange(PROMPT_WIDTH, dtype=np.int32)[None] + np.asarray(rows, np.int32)[:, None] + offset
        named = {SOURCE_KEY: "rule", TRUTH_KEY: "1", INFO_KEY: ""}
        return {PROMPT_KEY: ids % (VOCAB - 1) + 1, LENGTH_KEY: np.full(len(rows), PROMPT_WIDTH, np.int32),
                **{key: np.stack([_utf8(text, 8)] * len(rows)) for key, text in named.items()}}

    return objective, state, rollout, batch


def test_rows_rescored_a_chunk_at_a_time_score_as_the_whole_batch():
    """A call's five packed rows rescored a chunk at a time (`scored_rows`' `chunk_rows`) score as the whole
    batch does, within the rounding a batch of another size may lay out otherwise: two at a time and three at
    a time, a short last chunk filled to one shape with copies of the last row training no token, their
    scores dropped. A whole chunk's rows score bit for bit as those rows do alone."""
    from reference_error import assert_rows_near

    objective, state, _, _ = tiny_rollout()
    batches = [rollout_batch(seed) for seed in range(3)]
    packed = {name: np.concatenate([np.asarray(batch[name]) for batch in batches])[:5] for name in batches[0]}
    whole = scored_as(objective, state, packed)
    for chunk in (2, 3):
        chunked = scored_rows(objective, state.variables, packed, Progress(state.updates), chunk_rows=chunk)
        assert chunked.shape == whole.shape
        assert_rows_near(chunked, whole, f"rows scored {chunk} at a time", scaled=1e-5)
        alone = scored_as(objective, state, {name: column[:chunk] for name, column in packed.items()})
        np.testing.assert_array_equal(chunked[:chunk], alone)


def test_a_rollout_after_the_first_reuses_its_programs_and_reads_only_what_it_scores():
    """Sampling a group of the same prompt width again runs the programs the first rollout compiled, and the
    host reads the drawn rows and the group advantages by name and nothing else (`steady_state`). The prompts
    reach the device as each batch arrives, so only reads are held."""
    objective, state, rollout, batch = tiny_rollout()
    keys = [jax.random.key(index) for index in range(3)]
    rollout(state, batch(0), keys[0], objective=objective)
    with steady_state(allow=("host_to_device",)):
        rolled = [rollout(state, batch(offset), keys[offset], objective=objective) for offset in (1, 2)]
    assert all(rows[IDS_KEY].shape == (4, PROMPT_WIDTH + RESPONSE_WIDTH) for rows in rolled)


def test_a_filled_prompt_batchs_repeats_are_neither_admitted_nor_trained_on():
    """A prompt batch a stream filled out with repeats of its own rows (`FilledBatch`: `VALID_ROWS` marks the
    real ones) rolls out and admits a group of each real row alone (row 4408), a batch of no real row none;
    and a filled packed batch trains as its real rows do, whatever its repeats hold."""
    records = []
    objective, state, rollout, batch = tiny_rollout(log=records.append)
    responses = []
    for real in ([True, True, False, False], None, [False] * 4):
        marked = {} if real is None else {VALID_ROWS: np.asarray(real)}
        rolled = rollout(state, {**batch(0, (0, 1, 0, 1)), **marked}, jax.random.key(1),
                         objective=objective)
        responses.append(int(np.asarray(rolled[RESPONSE_MASK_KEY]).any(axis=1).sum()))
    assert [record.groups for record in records] == [2, 4, 0] and responses == [2 * 2, 4 * 2, 0]

    packed = {key: np.concatenate([np.asarray(value), np.asarray(rollout_batch(2)[key])[:1]])
              for key, value in rollout_batch(0).items()}
    filled = FilledBatch(4).map(packed)
    corrupted = {key: np.asarray(value).copy() for key, value in filled.items()}
    for key in (ADVANTAGES_KEY, OLD_LOG_PROBS_KEY, BEHAVIOR_LOG_PROBS_KEY):
        corrupted[key][3] = np.nan
    assert_filled_batch_invariants(objective, filled, corrupted, FilledBatch(4, real=False).map(packed))


@pytest.mark.parametrize("built", [0.7, 1.0])
def test_a_synchronous_collection_packs_the_likelihoods_its_live_objective_scores(built):
    """A synchronous collection's raw likelihoods are the sampler's, the policy at temperature 1: a GRPO
    objective reading its ratio at another `sampling_temperature` has its packed rows rescored under each
    step's weights at the progress its loss reads, whatever temperature the scheduler was built at (row
    18991), so its proximal column is the policy its loss scores."""
    def policy(temperature: float) -> GRPOObjective:
        return GRPOObjective(TinyHead(vocab_size=chat_vocab()), 8 + 4 - 1, sampling_temperature=temperature)

    scheduler, live, seen = rewarded(policy(built), temperature=1.3, top_k=5), policy(0.7), []

    def rollout(state, batch, key, *, objective):
        packed = scheduler(state, batch, key, objective=objective)
        seen.append((np.asarray(packed[OLD_LOG_PROBS_KEY]), scored_as(objective, state, packed)))
        return packed

    trainer_of(live, rollout, rate=0.0).fit(chat_prompts(), steps=2)
    assert len(seen) == 2
    for proximal, scored in seen:
        np.testing.assert_array_equal(proximal, scored)


def test_a_ppo_rollout_scores_its_actor_and_pays_its_kl_in_reward():
    """A PPO rollout packs its actor's likelihoods at the actor's `sampling_temperature` (row 17805), and one
    paying `reward_kl` subtracts that much of each sampled id's log ratio to the averaged policy from its
    reward, before its returns are estimated, where one paying none reads no reference."""
    (plain, free), (penalized, paying) = (build_ppo(sampling_temperature=0.7, **settings)
                                          for settings in ({}, {"reward_kl": 0.5}))
    assert not free.reads_reference(plain.objective) and paying.reads_reference(penalized.objective)
    state = penalized.place()[0]
    policy = jax.tree.map(lambda leaf: leaf + 0.25, state.variables["params"]["policy"])
    moved = dataclasses.replace(state, variables={
        **state.variables, "params": {**state.variables["params"], "policy": policy}})
    tasks = {"task_id": np.asarray([31, 32], np.int32)}
    unpaid, paid = (rollout(moved, tasks, jax.random.key(5), objective=trainer.objective)
                    for trainer, rollout in ((plain, free), (penalized, paying)))
    assert isinstance(plain.objective, PPOObjective) and isinstance(penalized.objective, PPOObjective)
    actor = penalized.objective.actor
    np.testing.assert_array_equal(np.asarray(unpaid[OLD_LOG_PROBS_KEY]),
                                  scored_as(plain.objective.actor, moved, unpaid, subtree="policy"))
    reference = scored_rows(actor, moved.averaged, paid, Progress(moved.updates), subtree="policy")
    sampled = np.asarray(paid[RESPONSE_MASK_KEY]) > 0
    rewards = np.array(unpaid[TOKEN_REWARDS_KEY], np.float32)
    ratio = np.asarray(paid[OLD_LOG_PROBS_KEY], np.float64) - np.asarray(reference, np.float64)
    rewards[sampled] -= (0.5 * ratio[sampled]).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(paid[TOKEN_REWARDS_KEY]), rewards)
    assert not np.array_equal(np.asarray(paid[RETURNS_KEY]), np.asarray(unpaid[RETURNS_KEY]))


def test_ppo_samples_its_actor_at_the_pass_count_the_step_scores():
    """A PPO cohort at one pass draws and packs the count its looped actor will replay."""
    from episode_support import VOCAB as vocabulary, TokenFeatures
    from test_text_rollout_contract import answered

    from dew.objectives.rl import PPORollout, ValueHead
    from dew.objectives.rl.episodes import EpisodeCollector
    from dew.training.rollout import passes_drawn

    model = CausalTransformer(vocab_size=vocabulary, **TINY_DECODER, dtype="float32",
                              loop=Loop(3, step_norm=False))
    objective = PPOObjective(model, 7, critic=ValueHead(TokenFeatures()))
    state = trainer_of(objective).initial_state()
    sampling = Sampling(temperature=1., eos_token_ids=tuple(range(vocabulary)))
    episodes = EpisodeCollector(objective.policy(state.variables), answered, lambda episode: 1.,
                                4, 4, 1, sampling=sampling)
    rollout = PPORollout(objective, episodes, groups=2)
    passes_drawn(rollout, lambda _: 1)
    batch = rollout(state, {"task_id": np.array([31], np.int32)}, jax.random.key(5), objective=objective)
    np.testing.assert_array_equal(batch[LOOP_PASSES], np.ones(2, np.int32))
    expected = scored_as(objective.actor, state, batch, subtree="policy")
    assert_rows_near(np.asarray(batch[OLD_LOG_PROBS_KEY]), expected, "one-pass PPO", scaled=1e-5)

    from test_rl_methods import Served, varying

    from dew.data.dataset import DataPartition, Loader, replayed
    from dew.objectives.rl.scheduler import Asynchronous

    class Publisher(Served):
        def load(self, variables, updates):
            expected = state.variables["params"]["policy"]
            jax.tree.map(np.testing.assert_array_equal, variables["params"], expected)
            super().load(variables, updates)

    serving = Publisher({"0": varying(0)})
    acquisition = Asynchronous(serving, serving, objective.actor, width=8, rows=2, ahead=0, max_lag=0)
    scheduler = RolloutScheduler(acquisition, groups=2, scorer=objective, estimates_advantages=False)
    loader = Loader(train=replayed(lambda _: iter([{"task_id": np.array([0])}])),
                    val=None, records=None, batch=1)
    try:
        (task,) = scheduler.tasks(loader).train(DataPartition())
        with pytest.raises(ValueError):
            scheduler(state, task, jax.random.key(5), objective=GRPOObjective(model, 7))
        remote = scheduler(state, task, jax.random.key(5), objective=objective)
        expected = scored_as(objective.actor, state, remote, subtree="policy")
        np.testing.assert_array_equal(remote[OLD_LOG_PROBS_KEY], expected)
    finally:
        scheduler.close()


def test_a_ppo_rollout_splits_its_rows_and_its_loss_states_its_actors_pooled_statistics():
    """A PPO rollout splits its rows as the scheduler packing them does (`PPORollout.splits_rows`), so its
    trainer may read a step in microbatches, and its objective's loss states its actor's pooled statistics as
    its own (`Aux.pooled`: the effective sample size, the token means), which a split step pools over its
    microbatches as the actor's own step does (row 19889: PPO's rollout refused a split and its loss dropped
    them, a split step logging its last microbatch's)."""
    from dew.batch import part
    from dew.objectives.base import Step

    trainer, rollout = build_ppo(split=2, behavior_importance=(0.5, 5.0))
    assert rollout.splits_rows and isinstance(trainer.objective, PPOObjective)
    state = trainer.place()[0]
    batch = rollout(state, {"task_id": np.asarray([31, 32], np.int32)}, jax.random.key(5),
                    objective=trainer.objective)
    step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=state.averaged)
    _, aux = trainer.objective.loss(state.variables, batch, step)
    _, actor = trainer.objective.actor.loss(part(state.variables, "policy"), batch,
                                            dataclasses.replace(step, ema=part(state.averaged, "policy")))
    assert "mismatch/ess" in actor.pooled and set(actor.pooled) <= set(aux.pooled), (actor.pooled, aux.pooled)


class ForklessCritic(nn.Module):
    """A critic that takes no forked calls (`fork_parents`)."""

    @nn.compact
    def __call__(self, ids, *, segment_ids=None, positions=None, train: bool = False):
        return jnp.zeros(ids.shape, jnp.float32)


class Collected:
    """A collector of finished sessions of one prompt, each sampled id's recorded support among them where
    `support`."""

    width, raw = 12, (-1.25, -1.75)

    def __init__(self, *, support: bool):
        self.support = ((4, 5, 6), (5, 6, 7)) if support else None

    def rows(self, tasks: int, samples: int) -> int:
        return tasks * samples

    def collect(self, snapshot, tasks, samples: int):
        call = Call((1, 2, 3), (4, 5), (-1.0, -1.0), "stop", 0, raw_log_probs=self.raw, support=self.support)
        return [[Session(str(task.id), str(task.id), sample, 0, (call,), Status.COMPLETED, float(sample))
                 for sample in range(samples)] for task in tasks]


def test_a_scheduler_packs_by_the_objective_it_runs_under_and_the_batch_its_pool_collected():
    """One scheduler shares its calls' prefixes under an objective whose model takes them and not under a PPO
    one whose critic does not, whichever it was built with; rows holding a sampler's support are rescored on
    it at temperature 1 as well, where rows holding none keep the raw likelihoods they recorded, unless
    another process's hold some: the pool rescores alike."""
    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=16)
    sharing, forkless = GRPOObjective(model, 11), PPOObjective(model, 12, critic=ForklessCritic())
    state = trainer_of(sharing, mesh=MeshSpec().build(jax.devices()[:1])).place()[0]
    valued = dataclasses.replace(state, variables={"params": {"policy": state.variables["params"]}})
    supported, bare = (RolloutScheduler(Synchronous(Collected(support=support)), groups=2, scorer=built,
                                        support_capacity=24)
                       for support, built in ((True, forkless), (False, sharing)))
    tasks = {"task_id": np.asarray([31, 32], np.int32)}

    def packed(scheduler, state, objective):
        return scheduler(state, tasks, jax.random.key(9), objective=objective)

    assert FORK_PARENTS_KEY not in packed(supported, valued, forkless)
    own, raw = packed(supported, state, sharing), packed(bare, state, sharing)
    assert FORK_PARENTS_KEY in own and SUPPORT_KEY in own and SUPPORT_KEY not in raw
    np.testing.assert_array_equal(raw[OLD_LOG_PROBS_KEY][np.asarray(raw[RESPONSE_MASK_KEY]) != 0],
                                  np.tile(np.float32(Collected.raw), 4))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_coordination, "from_every_process", lambda value: [value] + (
            [{"routing": None, "support": True, "documents": None, "head": None}]
            if isinstance(value, dict) and "support" in value else []))
        pooled = packed(bare, state, sharing)
    assert SUPPORT_KEY in pooled
    for rows in (own, pooled):
        np.testing.assert_array_equal(rows[OLD_LOG_PROBS_KEY], scored_as(sharing, state, rows))


class Routed:
    """A collector of finished sessions of one prompt, each call's engine routing record given: sample 0's
    `stack`, sample 1's `fresh` (`RolloutScheduler`'s cohort, row 19904)."""

    width = 12

    def __init__(self, stack: np.ndarray, fresh: np.ndarray):
        self.records = (stack, fresh)

    def rows(self, tasks: int, samples: int) -> int:
        return tasks * samples

    def collect(self, snapshot, tasks, samples: int):
        def call(sample: int) -> Call:
            return Call((1, 2, 3), (4, 5), (-1.0, -1.0), "stop", 0, raw_log_probs=(-1.25, -1.75),
                        routed_experts=self.records[sample % 2])
        return [[Session(str(task.id), str(task.id), sample, 0, (call(sample),), Status.COMPLETED,
                         float(sample)) for sample in range(samples)] for task in tasks]


@pytest.mark.parametrize("wrapped", [False, True], ids=["a decoder", "a multimodal wrapper's decoder"])
def test_a_cohort_of_stack_layer_and_per_entry_routing_records_packs_as_its_policy_replays_them(wrapped):
    """A looped mixture's GRPO cohort mixing a call whose engine recorded one routing entry a stack layer
    (an engine replaying a layer's choice on every pass, a call an earlier Dew recorded so) with one
    recording an entry each time a layer runs (row 19904): the scheduler reads each admitted rollout's
    records as its policy replays them (`RoutingEntries`: the decoder's, a wrapper's its decoder's, row
    20166; `sessions.per_entry_routing`) before its group plans its rows, so the pack lays both out at the
    policy's entries, the stack-layer record each entry its own layer's, where the two layouts as recorded
    disagree and are refused."""
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision

    loop = Loop(4, layers=(1, 3), exits=(0, 2), step_norm=False)
    decoder = CausalTransformer(vocab_size=16, emb_features=8, num_layers=4, num_heads=2, mlp_features=16,
                                max_seq_len=16, loop=loop, mixture=Mixture(experts=5, top_k=2))
    model = decoder if not wrapped else MultimodalTransformer(
        decoder, SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, image_size=8,
                              patch_size=4),
        GemmaProjector(text_width=8, patches_per_side=2, tokens_per_side=1), family="gemma3",
        image_token_id=15)
    physical = np.asarray(decoder.routing_entries())
    assert np.array_equal(model.routing_entries(), physical)
    forwarded = 4  # Its three prompt ids and its first sampled id: each a record's row.
    stack = np.broadcast_to(np.stack([np.arange(4), (np.arange(4) + 1) % 4], -1), (forwarded, 4, 2))
    fresh = np.full((forwarded, len(physical), 2), 3)
    objective = GRPOObjective(model, 11)
    state = trainer_of(objective, mesh=MeshSpec().build(jax.devices()[:1])).place()[0]
    scheduler = RolloutScheduler(Synchronous(Routed(stack.astype(np.int32), fresh.astype(np.int32))),
                                 groups=2, scorer=objective)
    packed = scheduler(state, {"task_id": np.asarray([31], np.int32)}, jax.random.key(9), objective=objective)
    records = np.asarray(packed[ROUTED_EXPERTS_KEY])[np.asarray(packed[ROUTED_KEY]) != 0]
    assert records.shape[1:] == (len(physical), 2)
    seen = {record.tobytes() for record in records}
    assert seen == {np.asarray(each, records.dtype).tobytes() for each in (stack[0, physical], fresh[0])}

    # The six-pass engine leaves ten repeated block entries before the coda entries.
    # A two-pass draw needs the first of those codas, past eight unused visits.
    pairs = np.array([(a, b) for a in range(5) for b in range(5) if a != b], np.int32)
    wide = np.broadcast_to(pairs[:19], (forwarded, 19, 2))
    scheduler = RolloutScheduler(Synchronous(Routed(wide, wide)), groups=2, scorer=objective)
    scheduler.draws_passes(lambda _: 2)
    packed = scheduler(state, {"task_id": np.asarray([31], np.int32)}, jax.random.key(9), objective=objective)
    records = np.asarray(packed[ROUTED_EXPERTS_KEY])[np.asarray(packed[ROUTED_KEY]) != 0]
    expected = wide[0, [0, 1, 2, 3, 4, 5, 1, 2, 1, 2, 14, 3, 3]]
    assert len(records)
    np.testing.assert_array_equal(records, np.broadcast_to(expected, records.shape))

    # A static phase drops its only exit, but the recording engine kept that coda's slots.
    from dew.objectives.rl.sessions import per_entry_routing

    full = decoder.clone(loop=dataclasses.replace(loop, exits=(2,)))
    call = Call((1, 2, 3), (4, 5), (-1.0, -1.0), "stop", 0, routed_experts=wide[:, :13])
    session = Session("31", "31", 0, 0, (call,), Status.COMPLETED, 1.0)
    replayed = per_entry_routing(session, full.with_passes(2), None, capacity=full)
    np.testing.assert_array_equal(replayed.calls[0].routed_experts, wide[:, :6])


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
    previous = int(record.ground_truth)
    followed = []
    for token in (int(word) for word in text.split()):
        followed.append(token == counted([[previous]], 2, high=COUNT_HIGH)[0, 1])
        previous = token
    return float(np.mean(followed)) if followed else 0.0


def counting_prompts(seed) -> dict:
    """Eight two-token prompts of the language from drawn first ids, each record naming its last token."""
    rows = counted(np.random.default_rng(seed).integers(LOW, COUNT_HIGH, size=(8, 1)), 2, high=COUNT_HIGH)
    return {PROMPT_KEY: rows, LENGTH_KEY: np.full(8, 2, np.int32),
            SOURCE_KEY: np.stack([_utf8("count", 8) for _ in rows]),
            TRUTH_KEY: np.stack([_utf8(str(int(last)), 8) for last in rows[:, -1]]),
            INFO_KEY: np.stack([_utf8("", 8) for _ in rows])}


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


def _drawn_ids(rng) -> dict[str, np.ndarray]:
    """Three rows of twelve ids over a vocabulary of 16, each trained after its fourth (a row's last three
    not), one drawn advantage a row."""
    rows, width = 3, 12
    mask = np.zeros((rows, width), np.float32)
    mask[:, 4:] = 1
    mask[-1, -3:] = 0
    return {IDS_KEY: rng.integers(1, 16, (rows, width)).astype(np.int32),
            SEGMENT_IDS_KEY: np.ones((rows, width), np.int32),
            POSITIONS_KEY: np.tile(np.arange(width, dtype=np.int32), (rows, 1)), RESPONSE_MASK_KEY: mask,
            ADVANTAGES_KEY: np.repeat(rng.standard_normal((rows, 1)), width, axis=1).astype(np.float32)}


def _centered_batch(seed):
    """Drawn ids (`_drawn_ids`), each with its sampler's head of four: the likeliest of a drawn distribution
    with their log-probabilities, a quarter of the heads cut to three (-1, -inf past them)."""
    rng = np.random.default_rng([0x5C0E, seed])
    batch = _drawn_ids(rng)
    drawn = rng.standard_normal((*batch[IDS_KEY].shape, 16)) * 2.0
    log_q = drawn - np.log(np.sum(np.exp(drawn), axis=-1, keepdims=True))
    heads = np.argsort(-log_q, axis=-1)[..., :4]
    sampler = np.take_along_axis(log_q, heads, axis=-1)
    cut = rng.random(batch[IDS_KEY].shape) < 0.25
    heads[..., -1], sampler[..., -1] = (np.where(cut, -1, heads[..., -1]),
                                        np.where(cut, -np.inf, sampler[..., -1]))
    return {**batch, HEAD_IDS_KEY: heads.astype(np.int32), HEAD_LOG_PROBS_KEY: sampler.astype(np.float32)}


def _distilled_batch(seed):
    """Drawn ids (`_drawn_ids`), each with its student's support of four, most holding the id, a quarter cut
    to three (-1 past them), and its teacher's log-probabilities there."""
    rng = np.random.default_rng([0x0B7E, seed])
    batch = _drawn_ids(rng)

    def support_of(token, inside: bool):
        others = rng.choice(np.setdiff1d(np.arange(16), [token]), 4 - inside, replace=False)
        return np.concatenate([[token], others]) if inside else others

    support = np.stack([np.stack([support_of(token, rng.random() < 0.7) for token in row])
                        for row in batch[IDS_KEY]])
    support[..., -1] = np.where(rng.random(support.shape[:2]) < 0.25, -1, support[..., -1])
    return {**batch, DISTILLED_SUPPORT_KEY: support.astype(np.int32),
            TEACHER_LOG_PROBS_KEY: rng.standard_normal(support.shape).astype(np.float32)}


def _policy_dense(log_p, old, reference, advantages, beta: float):
    """verl's GRPO terms (`compute_policy_loss_vanilla`, `kl_penalty_forward`) a token: the worse of the
    surrogate and the one of its ratio clipped by 0.2, a negative advantage's at most 3 times it (dual clip),
    and `beta` times the k3 estimate of the KL to the reference, a token's at most 10."""
    ratio, drift = jnp.exp(log_p - old), reference - log_p
    worse = -jnp.minimum(advantages * ratio, advantages * jnp.clip(ratio, 0.8, 1.2))
    capped = jnp.where(advantages < 0, jnp.minimum(worse, -3 * advantages), worse)
    return capped + beta * jnp.minimum(jnp.exp(drift) - drift - 1, 10)


def _oprd_dense(logits, batch, targets, ascent):
    """On-policy reverse distillation's projected surrogate (`chunked.oprd_surrogate_loss`) over the full
    vocabulary's `logits` read at each support: each token's ascent projected on its descent toward the
    teacher, nothing where the two disagree."""
    ids, teacher = (jnp.asarray(batch[key])[:, 1:] for key in (DISTILLED_SUPPORT_KEY, TEACHER_LOG_PROBS_KEY))
    z = jnp.take_along_axis(logits, jnp.maximum(ids, 0), axis=-1)
    valid = (ids >= 0) & (targets >= 0)[..., None]
    log_pi, log_teacher = (jax.nn.log_softmax(jnp.where(valid, side, -jnp.inf), axis=-1, where=valid)
                           for side in (z, teacher.astype(z.dtype)))
    pi = jnp.where(valid, jnp.exp(log_pi), 0.0)
    ratio = jnp.where(valid, log_pi - log_teacher, 0.0)
    raw = jnp.where(valid, -pi * (ratio - jnp.sum(pi * ratio, axis=-1, keepdims=True)), 0.0)
    direction = raw / jnp.sqrt(jnp.sum(raw * raw, axis=-1, keepdims=True) + jnp.finfo(z.dtype).tiny)
    ascending = jnp.where(valid, ascent[..., None] * ((ids == targets[..., None]) - pi), 0.0)
    projection = jnp.where(jnp.any(valid, axis=-1), jnp.sum(ascending * direction, axis=-1), 0.0)
    coefficient = jax.lax.stop_gradient(jnp.maximum(projection, 0.0)[..., None] * direction)
    return -0.5 * jnp.sum(coefficient * jnp.where(valid, z, 0.0))


def _centered_dense(logits, batch, targets, ascent):
    """Score centering's correction (Marek and Ryabinin, eq. 8) over the full vocabulary's `logits`: each
    trained token's ascent times `sum_{v in H} sg(q_v - rho p_v) log p_v`, `rho` the sampler's tail mass over
    the policy's."""
    heads, sampler = (jnp.asarray(batch[key])[:, 1:] for key in (HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY))
    log_p = jnp.take_along_axis(jax.nn.log_softmax(logits), jnp.maximum(heads, 0), axis=-1)
    valid = (heads >= 0) & (targets >= 0)[..., None]
    p = jax.lax.stop_gradient(jnp.where(valid, jnp.exp(log_p), 0.0))
    q = jnp.where(valid, jnp.exp(sampler.astype(log_p.dtype)), 0.0)
    q_tail, p_tail = 1.0 - jnp.sum(q, axis=-1), 1.0 - jnp.sum(p, axis=-1)
    rho = jnp.where(p_tail > 0, q_tail / jnp.where(p_tail > 0, p_tail, 1.0), 0.0)
    coefficient = jax.lax.stop_gradient(jnp.where(valid, q - rho[..., None] * p, 0.0))
    return jnp.sum(ascent[..., None] * coefficient * jnp.where(valid, log_p, 0.0))


GRPO_SEEDS = 64
"""Check 1's declared seeds for a GRPO step against its dense formula: its loss a scalar a draw, one error
each, which sixteen left inconclusive."""


def grpo_loss(objective, params, reference, batch, updates=0):
    step = Step(step=jnp.asarray(updates), key=jax.random.key(0), ema=reference)
    return objective.loss(params, batch, step)[0].mean()[0]


@pytest.mark.parametrize(("settings", "drawn", "added"), [
    ({"beta": 0.5}, lambda seed: _drawn_ids(np.random.default_rng(seed)), None),
    ({"score_centering": True}, _centered_batch, _centered_dense),
    ({"oprd_lambda": 0.5}, _distilled_batch, _oprd_dense),
], ids=["held to its reference", "centering its scores", "distilling on-policy"])
def test_a_grpo_step_is_its_dense_formula_over_the_policys_full_logits(settings, drawn, added):
    """A GRPO step's loss and its parameters' gradient are verl's written out over the policy's full logits,
    tempered as the sampler's, the mean over the trained tokens (check 1): old likelihoods past every clip
    point, the KL to a reference beside; or, its old and behavior likelihoods the policy's, score centering's
    correction or on-policy distillation's surrogate added to it, at each trained token's ascent in its
    log-probability: the dense surrogate's own negative derivative there, held still, its advantage times its
    ratio to the old likelihood, which a program scoring the policy apart from the one that recorded it may
    round a few ulps from one."""
    model, temperature = TinyHead(vocab_size=16), 0.7
    objective = GRPOObjective(model, 11, sampling_temperature=temperature, **settings)
    initialize = jax.jit(objective.init)

    def draw(seed):
        params, reference = (initialize(jax.random.key(at)) for at in (seed, seed + 1000))
        batch = drawn(seed)
        old = np.asarray(objective.packed_log_probs(params, batch))
        if added is None:
            old = old + np.random.default_rng([seed, 1]).normal(0, 1, old.shape).astype(old.dtype)
        return params, reference, {**batch, OLD_LOG_PROBS_KEY: old, BEHAVIOR_LOG_PROBS_KEY: old}

    def formula(params, reference, batch):
        ids = jnp.asarray(batch[IDS_KEY])

        def logits_of(params):
            # The head's product of the policy's states, at the parameters' precision (a float64 truth's).
            states = model.apply(params, ids, method=TinyHead.hidden_states)[:, :-1]
            return states @ params["params"]["lm_head"]["kernel"] / temperature

        def scored(logits):
            return jnp.take_along_axis(jax.nn.log_softmax(logits), ids[:, 1:, None], axis=-1)[..., 0]

        logits = logits_of(params)
        mask, old, advantages = (jnp.asarray(batch[key], logits.dtype)[:, 1:] for key in (
            RESPONSE_MASK_KEY, OLD_LOG_PROBS_KEY, ADVANTAGES_KEY))
        log_p, held = scored(logits), scored(logits_of(reference))

        def policy(log_p, beta):
            return jnp.sum(mask * _policy_dense(log_p, old, held, advantages, beta))

        total = policy(log_p, settings.get("beta", 0.0))
        if added is not None:
            ascent = jax.lax.stop_gradient(-jax.grad(policy)(log_p, 0.0))
            total += added(logits, batch, jnp.where(mask != 0, ids[:, 1:], -1), ascent)
        return total / jnp.sum(mask)

    assert_as_exact(jax.value_and_grad(functools.partial(grpo_loss, objective)), jax.value_and_grad(formula),
                    draw, f"a GRPO step of {settings}", seeds=GRPO_SEEDS)


def test_a_grpo_term_refuses_a_batch_without_its_columns_and_ends_with_its_decay():
    """Score centering refuses a batch of no heads and, of a host's batch and a compiled step's, heads named
    by a float dtype (row 18765); on-policy distillation refuses a batch of no support and one of one teacher
    entry a token, which would broadcast to a uniform teacher over each, and past its decay's updates the
    step is its policy term alone."""
    plain, centering, distilling = (GRPOObjective(TinyHead(vocab_size=16), 11, **settings) for settings in (
        {}, {"score_centering": True}, {"oprd_lambda": 0.5, "oprd_decay_steps": 4}))
    params = plain.init(jax.random.key(0))
    centered, distilled = ({**batch, OLD_LOG_PROBS_KEY: old, BEHAVIOR_LOG_PROBS_KEY: old} for batch, old in (
        (drawn(0), np.zeros((3, 12), np.float32)) for drawn in (_centered_batch, _distilled_batch)))
    teacher = distilled[TEACHER_LOG_PROBS_KEY]
    scheduled = GRPOObjective(TinyHead(vocab_size=16), 11, oprd_lambda=0.5, oprd_decay_steps=4, oprd_top_k=4)
    columns = (DISTILLED_SUPPORT_KEY, TEACHER_LOG_PROBS_KEY)
    missing = {name: value for name, value in distilled.items() if name not in columns}
    for objective, batch in (
            (scheduled, missing),
            (centering, {key: value for key, value in centered.items() if key != HEAD_IDS_KEY}),
            (distilling, {key: value for key, value in distilled.items() if key != DISTILLED_SUPPORT_KEY}),
            (distilling, {**distilled, TEACHER_LOG_PROBS_KEY: teacher[..., :1]})):
        with pytest.raises(ValueError):
            grpo_loss(objective, params, None, batch)
    named = {**centered, HEAD_IDS_KEY: np.asarray(centered[HEAD_IDS_KEY], np.float32) + 0.5}
    for admit in (centering.admit, centered_heads_valid):
        with pytest.raises(ValueError):
            admit(named)
    ended, alone = (grpo_loss(objective, params, None, distilled, updates=4)
                    for objective in (distilling, plain))
    assert float(ended) == float(alone) != float(grpo_loss(distilling, params, None, distilled))
    from dew.objectives.rl.scheduler import reads_reference

    expired = {**missing, **{key: distilled[key][..., :0] for key in columns}}
    assert reads_reference(scheduled, 3) and not reads_reference(scheduled, 4)
    with pytest.raises(ValueError):
        grpo_loss(scheduled, params, None, expired, updates=3)
    trainer = trainer_of(scheduled)
    state = trainer.initial_state()
    with pytest.raises(ValueError):
        trainer.compile(state, expired)
    assert float(grpo_loss(scheduled, params, None, expired, updates=4)) == float(alone)
    from jax.experimental import checkify

    def after_decay(at):
        return grpo_loss(scheduled, params, None, expired, updates=at)

    staged = jax.jit(after_decay)
    assert not np.isfinite(staged(jnp.asarray(3)))
    np.testing.assert_array_equal(staged(jnp.asarray(4)),
                                  jax.jit(lambda: grpo_loss(plain, params, None, distilled, updates=4))())
    checked = jax.jit(checkify.checkify(after_decay))
    for at in (3, 4):
        error, _ = checked(jnp.asarray(at))
        assert (error.get() is None) == (at == 4)

    # A fixed-width external teacher can be just as empty as a zero-width one. A dummy row's
    # columns are immaterial, as are the columns after the last committed teacher update.
    external = trainer_of(distilling, mesh=MeshSpec().build(jax.devices()[:1]))
    initial = external.place()[0]
    step = external.compile(initial, distilled)
    for name, empty in ((DISTILLED_SUPPORT_KEY, -1), (TEACHER_LOG_PROBS_KEY, -np.inf)):
        corrupt = {**distilled, name: distilled[name].copy()}
        corrupt[name][0, 4] = empty
        with pytest.raises(ValueError):
            step(initial, corrupt)
        assert bool(distilling.admit_at({**corrupt, VALID_ROWS: np.array([False, True, True])}, 3))
        assert float(grpo_loss(distilling, params, None, corrupt, updates=4)) == float(alone)

    # A rejected sequence contributes no policy gradient. Even if they
    # all fail the band, missing active-teacher columns are still invalid.
    filtered = GRPOObjective(TinyHead(vocab_size=16), 11, oprd_lambda=0.5, oprd_decay_steps=4,
                             oprd_top_k=4, geometric_mask=(0.99, 1.01))
    rejected = {**expired, BEHAVIOR_LOG_PROBS_KEY: expired[OLD_LOG_PROBS_KEY] - 1}
    gradient = jax.jit(jax.grad(lambda p, at: grpo_loss(filtered, p, None, rejected, updates=at)))
    assert any(not np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradient(params, jnp.asarray(3))))
    assert all(np.all(leaf == 0) for leaf in jax.tree.leaves(gradient(params, jnp.asarray(4))))

    # A compiled transform drops all support, including the score columns.
    _, state, step = stepping(distilled, change="teacher removed", objective=scheduled, split=3)
    for at in (0, 4):
        state = dataclasses.replace(state, updates=jnp.asarray(at, state.updates.dtype))
        state, _, _, _, accepted, committed = step(state, distilled)
        assert bool(committed.admitted) == bool(accepted) == (at == 4)
        assert int(state.updates) == at + int(at == 4)


def test_a_multimodal_policy_admits_only_the_ids_its_head_scores():
    """The image token and padding rows have input embeddings but no logits to train."""
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision

    model = MultimodalTransformer(
        CausalTransformer(vocab_size=32, output_vocab=16, emb_features=8, num_layers=1, num_heads=2,
                          mlp_features=16, max_seq_len=16),
        SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, image_size=8,
                     patch_size=4),
        GemmaProjector(text_width=8, patches_per_side=2, tokens_per_side=1), family="gemma3",
        image_token_id=31)
    distilling = GRPOObjective(model, 11, oprd_lambda=0.5)
    centered = GRPOObjective(model, 11, score_centering=True)
    for batch, key, admit in ((_distilled_batch(0), DISTILLED_SUPPORT_KEY,
                              functools.partial(distilling.admit_at, updates=0)),
                             (_centered_batch(0), HEAD_IDS_KEY, centered.admit_device)):
        assert bool(admit(batch))
        batch[key][0, 4, 0] = 16
        assert not bool(admit(batch))


# --- a head's selected columns, its table split over devices --------------------

SPLIT_VOCAB, SPLIT_WIDTH = 512, 16


def selected_loss(kind: str, *, tied: bool, softcap=None, whole: bool = False):
    """`loss(trained, given)` of a head read at a few columns a token: score centering's, a support's replay
    or on-policy reverse distillation's, `trained` its states, table, scale and bias. With `whole`, the same
    loss over the head's whole logits, which reads none of the selected columns' product or derivatives."""
    def loss(trained, given):
        states, table, scale, bias = trained
        targets, ids, heads, log_probs, ascent = given
        head = OutputTable(table, vocab_major=tied, scale=scale, bias=bias, softcap=softcap)
        read = (head.logits(states),) if whole else (states, head)
        if kind == "centering":
            scored = logits_centered_score_loss if whole else centered_score_loss
            return scored(*read, targets, ids, heads, log_probs, ascent, temperature=0.7)[0]
        if kind == "distilling":
            scored = logits_oprd_surrogate_loss if whole else oprd_surrogate_loss
            return scored(*read, targets, ids, heads, ascent, temperature=0.7)[0]
        rows, positions, _ = ids.shape
        owners = jnp.broadcast_to(jnp.arange(positions, dtype=jnp.int32)[:, None], ids.shape)
        scored = logits_support_log_probs if whole else support_log_probs
        return jnp.sum(scored(*read, targets, ids.reshape(rows, -1), owners.reshape(rows, -1),
                              temperature=0.7)[0])

    return loss


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("kind", "tied", "axes", "table", "rows", "given"), [
    ("centering", True, {"fsdp": 4}, P("fsdp", None), "fsdp", P("fsdp")),
    ("centering", False, {"fsdp": 4}, P("fsdp", None), "fsdp", P()),
    ("centering", True, {"fsdp": 2, "tensor": 2}, P(("fsdp", "tensor"), None), "fsdp", P("fsdp")),
    ("centering", False, {"fsdp": 2, "tensor": 2}, P("fsdp", "tensor"), "fsdp", P(None, "fsdp")),
    ("replaying", True, {"fsdp": 4}, P("fsdp", None), "fsdp", P("fsdp")),
    ("distilling", True, {"data": 2, "tensor": 2}, P("tensor", None), "data", P("data", None, "tensor")),
    ("centering", True, {"fsdp": 4}, P(None, None), None, P()),
], ids=["tied", "untied, its ids whole", "tied over two axes",
        "untied over two axes, its ids split otherwise",
        "a support's replay", "a support split where the states are not", "nothing split"])
def test_a_head_read_at_selected_columns_over_a_mesh_scores_as_on_one_device(kind, tied, axes, table, rows,
                                                                             given):
    """A head's selected columns scored off a table split over Explicit axes (row 17804): the loss, its
    gradient by the states, table, scale and bias and a forward tangent are the unsplit head's to float64's
    rounding, wherever the ids lie, and no device gathers the table. Held in bf16, which takes them by a
    derivative of its own, forward and reverse, they are on par with the loss over the bf16 head's whole
    logits (check 1), at the highest matmul precision too where the ids are split otherwise (row 19707)."""
    # The data axis takes the devices no other does.
    mesh = MeshSpec(**{name: size for name, size in axes.items() if name != "data"},
                    explicit=tuple(axes)).build(jax.devices()[:4])
    softcap = 30.0 if kind == "centering" and tied else None

    def running(*, whole: bool = False):
        loss = selected_loss(kind, tied=tied, softcap=softcap, whole=whole)

        def run(trained, moved, given):
            tangent = jax.jvp(lambda trained: loss(trained, given), (trained,), (moved,))[1]
            return *jax.value_and_grad(loss)(trained, given), tangent
        return run

    def drawn(seed, dtype=jnp.bfloat16, wide=jnp.float32):
        rng = np.random.default_rng([17804, seed])
        ids = rng.integers(0, SPLIT_VOCAB, (4, 8, 4)).astype(np.int32)

        def side():
            table = rng.normal(size=(SPLIT_VOCAB, SPLIT_WIDTH)) * 0.3
            return tuple(jnp.asarray(leaf, dtype) for leaf in (
                rng.normal(size=(4, 8, SPLIT_WIDTH)) * 0.3, table if tied else table.T,
                rng.uniform(0.5, 1.5, SPLIT_VOCAB), rng.normal(size=SPLIT_VOCAB) * 0.1))

        trained, moved = side(), side()
        weighed = (rng.normal(size=ids.shape) - 2.0, rng.normal(size=(4, 8)) - 2.0,
                   rng.uniform(0.2, 1.0, (4, 8)))
        return trained, moved, (jnp.asarray(ids[..., 0]), jnp.asarray(ids),
                                *(jnp.asarray(leaf, wide) for leaf in weighed))

    columns = P(table[0] if tied else table[1])
    head = (P(rows), table, columns, columns)

    def laid_out(put, sides):
        return [tuple(put(leaf, NamedSharding(mesh, P(*spec[:leaf.ndim])))
                      for leaf, spec in zip(side, laid, strict=True))
                for side, laid in zip(sides, (head, head, (given,) * 5), strict=True)]

    with jax.enable_x64(new_val=True):
        sides = drawn(0, jnp.float64, jnp.float64)
        whole, split = jax.jit(running())(*sides), laid_out(jax.device_put, sides)
        with jax.set_mesh(mesh):
            compiled = jax.jit(running()).lower(*split).compile()
            got = compiled(*split)
        for mine, theirs in zip(jax.tree.leaves(got), jax.tree.leaves(whole), strict=True):
            assert_computes_the_oracle(np.asarray(mine), np.asarray(theirs), f"{kind} over {axes}",
                                       roundings=128)
    assert not [instruction for instruction in hlo_instructions(compiled).values()
                if instruction.op == "all-gather" and {SPLIT_VOCAB, SPLIT_WIDTH} <= set(instruction.dims)]

    def split_run(*sides):
        return jax.tree.map(lambda leaf: jax.sharding.reshard(leaf, NamedSharding(mesh, P())),
                            running()(*laid_out(jax.sharding.reshard, sides)))

    for precision in ("default", "highest") if given == P(None, "fsdp") else ("default",):
        with jax.default_matmul_precision(precision), jax.set_mesh(mesh):
            assert_as_exact(split_run, dew_path(running(whole=True)), drawn,
                            f"a bf16 head's selected columns, {kind} over {axes} at {precision}", seeds=8)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("along", "tied", "precision"), [
    ("devices", True, "default"), ("devices", True, "highest"), ("devices", False, "default"),
    ("blocks", True, "default"), ("blocks", False, "default")])
def test_a_selected_columns_bf16_gradient_rounds_once(along, tied, precision):
    """The bf16 states, table, scale and bias of a head read at selected columns take the fp32 gradient
    rounded once, whether what they sum lies on several devices or in several scanned blocks of tokens
    (`SUPPORT_BLOCK`): terms of 64, 0.25, -64 and 0.25, whose small ones a rounding between loses (row
    17804)."""
    terms, half, shard = (64.0, 0.25, -64.0, 0.25), SPLIT_WIDTH // 2, SPLIT_VOCAB // 4
    states, table = np.zeros((4, 4, SPLIT_WIDTH)), np.zeros((SPLIT_VOCAB, SPLIT_WIDTH))
    ascent = np.ones((4, 4), np.float32)
    for at, term in enumerate(terms):
        table[at * shard, half:] = term
        if along == "devices":
            states[at, :, :half] = term
        else:
            ascent[:, at] = term
    if along == "blocks":
        # Its last column reads 1 off each table row, so the scale's gradient sums the terms too.
        states[..., :half] = states[..., -1] = table[:, -1] = 1.0
    ids = np.broadcast_to(np.arange(4, dtype=np.int32) * shard, (4, 4, 4))
    given = (jnp.ones((4, 4), jnp.int32), jnp.asarray(ids), jnp.full(ids.shape, -np.log(4.0), jnp.float32),
             jnp.full((4, 4), -2.0, jnp.float32), jnp.asarray(ascent))
    trained = tuple(jnp.asarray(leaf, jnp.bfloat16) for leaf in (
        states, table if tied else table.T, np.ones(SPLIT_VOCAB), np.zeros(SPLIT_VOCAB)))
    mesh = MeshSpec(fsdp=4, explicit=("fsdp",)).build(jax.devices()[:4])
    for kind, ids_a_token in (("centering", 5), ("replaying", 1)):
        with pytest.MonkeyPatch.context() as mp:
            if along == "blocks":
                mp.setattr(chunked, "SUPPORT_BLOCK", 4 * ids_a_token)
            gradient = jax.grad(selected_loss(kind, tied=tied))
            with jax.default_matmul_precision(precision):
                wide = gradient(jax.tree.map(lambda leaf: leaf.astype(jnp.float32), trained), given)
                alone = gradient(trained, given)
                with jax.set_mesh(mesh):
                    split = jax.jit(gradient)(*jax.device_put((trained, given),
                                                              NamedSharding(mesh, P("fsdp"))))
        for got in (alone, split):
            jax.tree.map(lambda mine, held: np.testing.assert_array_equal(
                np.asarray(mine), np.asarray(held.astype(jnp.bfloat16))), got, wide)


@pytest.mark.parametrize(("kind", "tied", "kept", "idle"), [
    ("centering", True, 4, "all-gather"), ("replaying", False, 50, "collective-permute")])
def test_a_selected_heads_step_on_eight_b300s_moves_less_than_its_table_twice(kind, tied, kept, idle):
    """A 65,536-column bf16 head split over eight B300s trains at a few columns a token, four a token by
    passing its rows' states round the devices and never gathering its table, fifty by gathering it once, in
    less scratch than the table (centering) and under twice its bytes moved (row 17804)."""
    mesh = MeshSpec(fsdp=8, explicit=("fsdp",)).build(compile_only_gpus("sm103", 8))
    vocab, width, rows, positions = 65536, 1024, 8, 256

    def shape(sizes, dtype):
        return jax.ShapeDtypeStruct(sizes, dtype, sharding=NamedSharding(mesh, P("fsdp")))

    def loss(states, table, given):
        return selected_loss(kind, tied=tied)((states, table, None, None), given)

    each = shape((rows, positions), jnp.float32)
    given = (shape((rows, positions), jnp.int32), shape((rows, positions, kept), jnp.int32),
             shape((rows, positions, kept), jnp.float32), each, each)
    with assumed("sm103"), jax.set_mesh(mesh):
        compiled = jax.jit(jax.value_and_grad(loss, argnums=(0, 1))).lower(
            shape((rows, positions, width), jnp.bfloat16),
            shape((vocab, width) if tied else (width, vocab), jnp.bfloat16), given).compile()
    instructions, table = hlo_instructions(compiled).values(), vocab * width * 2
    moved = [instruction for instruction in instructions if instruction.op in (
        "collective-permute", "all-gather", "all-reduce", "reduce-scatter", "all-to-all")]
    assert not [instruction for instruction in moved if instruction.op == idle and (
        idle == "collective-permute" or {vocab, width} <= set(instruction.dims))]
    assert sum(math.prod(instruction.dims) * (2 if instruction.element == "bf16" else 4) * instruction.runs
               for instruction in moved) < 2 * table
    assert kind != "centering" or compiled_memory(compiled).temp < table


# --- media beside split tokens, and a sparse observer ---------------------------


def test_each_shard_of_split_tokens_is_read_beside_its_own_columns_of_a_batch(monkeypatch):
    """`aligned_local_chunks` gives each of a process's shards of the tokens with the other columns cut at it:
    shards on a diagonal of rows and positions (row 19088), a companion split otherwise laid on the tokens'
    own split (row 19089), which every process does where any one's do not line up (row 19282); and a field
    bounds its media tokens' ids on the device, in a run and as a step compiles alone (row 19191)."""
    media = inputs.MEDIA_INDEX_FIELDS[0]
    tokens = np.asarray([[1, 2, 99, 4], [3, 4, 5, 6], [6, 7, 8, 99], [9, 10, 11, 12]], np.int32)
    index = np.full((4, 4), -1, np.int32)
    index[0, 2], index[2, 3] = 0, 1

    class Device(NamedTuple):
        id: int
        process_index: int

    def held(values, boxes, processes=(0, 0)):
        # An array split over a pool, a box a device, those of this process (0) addressable.
        placed = {Device(at, process): tuple(slice(*side) for side in box)
                  for at, (process, box) in enumerate(zip(processes, boxes, strict=True))}
        return SimpleNamespace(
            shape=values.shape, ndim=values.ndim, size=values.size, dtype=values.dtype,
            is_fully_addressable=False, sharding=SimpleNamespace(devices_indices_map=lambda shape: placed),
            addressable_shards=[SimpleNamespace(index=box, data=values[box])
                                for device, box in placed.items() if device.process_index == 0])

    above, below, every = ((0, 2), (0, 4)), ((2, 4), (0, 4)), ((0, 4), (0, 4))
    pooled = held(tokens, (above, below), (0, 1))
    assert inputs._owned_alike(pooled, held(index, (above, below), (0, 1)), 2)
    assert not inputs._owned_alike(pooled, held(index, (every, above), (0, 1)), 2)

    diagonal, rows = held(tokens, (((0, 2), (0, 2)), ((2, 4), (2, 4)))), held(index, (above, below))
    with monkeypatch.context() as patched:
        patched.setattr(inputs, "_is_partial_array", lambda leaf: leaf is diagonal or leaf is rows)
        chunks = inputs.aligned_local_chunks({"tokens": diagonal, media: index, "rows": rows})
    assert [box for box, _ in chunks] == [(slice(0, 2),) * 2, (slice(2, 4),) * 2]
    for box, chunk in chunks:
        for name in (media, "rows"):
            np.testing.assert_array_equal(chunk[name], index[box])

    mesh = jax.make_mesh((2, 2), ("data", "seq"), devices=jax.devices()[:4])
    crossed = {"a": jax.device_put(tokens, NamedSharding(mesh, P(None, "seq"))),
               "b": jax.device_put(index, NamedSharding(mesh, P("data")))}
    with monkeypatch.context() as patched:
        # This process holds its first shard alone, as a pool of one device a process holds it.
        patched.setattr(inputs, "_is_partial_array", lambda leaf: isinstance(leaf, jax.Array))
        patched.setattr(inputs, "_dedup_shards", lambda leaf: {
            tuple(side.start or 0 for side in shard.index): (shard.index, shard)
            for shard in leaf.addressable_shards[:1]})
        patched.setattr(inputs, "_owned_boxes", lambda leaf, axes: {
            device.id: [inputs._slice_bounds(box, leaf.shape, axes)]
            for device, box in leaf.sharding.devices_indices_map(leaf.shape).items()})
        ((box, chunk),) = inputs.aligned_local_chunks(crossed)
    np.testing.assert_array_equal(chunk["a"], tokens[box])
    np.testing.assert_array_equal(chunk["b"], index[box])

    field = Field("text", (4,), table=TokenTable(rows=20, replaced=frozenset({99}), media=True))
    for scope in (contextlib.nullcontext(), executable_only()):
        with scope:
            field.bounded(inputs.ModelInputs(jnp.asarray(tokens), {media: jnp.asarray(index)}))


class Kept(DeviceStep):
    def __call__(self, batch):
        return batch


def test_a_sparse_observer_waits_for_no_step_it_does_not_read():
    """`Observe(1000, ...)` beside a `DeviceStep`, whose verdict the run reads back, blocks on no step but the
    ones it is due at, where one reading every step blocks at each."""
    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=8, dtype="float32")
    trainer = trainer_of(LMObjective(model, 7), mesh=MeshSpec().build(jax.devices()[:1]))
    data = Pipeline(Memory([{"text": np.ones(8, np.int32)}] * 12)).batch(2).map(Kept())
    read, blocked = trainer_module.read_taken, []

    def reading(*args, **settings):
        blocked[-1] += settings.get("wait", True) and settings.get("agree", True)
        return read(*args, **settings)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer_module, "read_taken", reading)
        for every, due in ((1000, [3]), (1, [1, 2, 3])):
            observe = Observe(every, lambda state: int(state.step))
            blocked.append(0)
            trainer.fit(data, steps=3, log_every=100, observe=observe)
            assert observe.values == [(step, step) for step in due]
    assert blocked[1] - blocked[0] == 2, blocked


# --- packed sessions -----------------------------------------------------------

HEAD = {"head_ids": ((3, 5, -1), (7, 2, 1)),
        "head_log_probs": ((-0.25, -1.5, -np.inf), (-0.5, -1.0, -3.0))}
"""The sampler's head of each of a call's two sampled ids, the first's cut to two."""


def session(index: int = 0, status: Status = Status.COMPLETED, prompt=(1, 2, 3), tokens=(5, 2),
            **head) -> Session:
    """A session of one call rewarded 1."""
    return Session("t", "g", 0, index, (Call(prompt, tokens, (-0.25,) * len(tokens), "length", 0, **head),),
                   status, 1.0)


def test_a_packed_rollout_batch_counts_its_tokens_as_its_scorer_lays_them_out():
    """A packed rollout batch (`pack`), which holds no text field, counts its tokens as the scorer lays its
    rows out (`packed_coordinates`): each chain's real inputs (`real_lengths`) and each row's sampled ids,
    the targets its loss scores (`scored_tokens`), none of a prompt's (row 17565)."""
    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=16, dtype="float32")
    objective, drawn = GRPOObjective(model, 15), (((1, 2, 3), (5, 2)), ((4, 5), (6, 7, 1)), ((1, 2), (3,)))
    batch = pack([dataclasses.replace(session(prompt=prompt, tokens=tokens), group=str(at))
                  for at, (prompt, tokens) in enumerate(drawn)], 16, rows=2)
    assert sorted(objective.real_lengths(batch)) == [3, 5, 5]
    scored = objective.scored_tokens(batch)
    assert scored.shape == (2,) and int(scored.sum()) == sum(len(tokens) for _, tokens in drawn), scored


def test_a_packed_batch_adds_a_callers_shaping_to_each_calls_reward():
    """`pack`'s `shaping`, a caller's own addition to each call's reward by session, reaches the advantages it
    packs as `advantages` reads it: two sessions of a group rewarded alike hold none without it, and with one
    penalized, its sampled ids hold less than its peer's."""
    sessions, shaping = [session(index) for index in range(2)], {0: [-0.5]}
    plain, shaped = pack(sessions, 8, rows=2), pack(sessions, 8, rows=2, shaping=shaping)
    sampled = np.asarray(shaped[RESPONSE_MASK_KEY]) != 0
    given = np.float32([values[0] for values in advantages(sessions, shaping=shaping)])
    assert given[0] < 0 < given[1] and not np.any(np.asarray(plain[ADVANTAGES_KEY]))
    np.testing.assert_array_equal(np.asarray(shaped[ADVANTAGES_KEY])[sampled],
                                  given[np.asarray(shaped[SESSION_INDEX_KEY])[sampled]])


def test_a_packed_session_carries_each_sampled_ids_head_at_its_column():
    """A session's calls recording their sampler's heads pack them at their sampled ids' columns, every other
    column of no mass, and a pack of none but masked sessions keeps the columns (row 17700); a head of
    another size than its id's tokens, or an id of no mass holding a probability, is refused. A pack under
    score centering (`centered`) whose trained call recorded no head, or one of absent entries alone, is
    refused, a masked session's heads beside it or not (row 17775), and one that trains no call is taken."""
    packed = pack([session(**HEAD)], 8, rows=1)
    sampled = np.asarray(packed[RESPONSE_MASK_KEY]) != 0
    for key, held, absent in ((HEAD_IDS_KEY, HEAD["head_ids"], -1),
                              (HEAD_LOG_PROBS_KEY, np.float32(HEAD["head_log_probs"]), -np.inf)):
        np.testing.assert_array_equal(packed[key][sampled], held)
        assert (packed[key][~sampled] == absent).all()
    truncated, headless = session(status=Status.TRUNCATED, **HEAD), session(1)
    masked = pack([truncated], 8, rows=1, truncation="mask")
    assert {key: np.shape(value) for key, value in masked.items()} == {
        key: np.shape(value) for key, value in packed.items()}
    assert not np.asarray(masked[RESPONSE_MASK_KEY]).any() and (masked[HEAD_IDS_KEY] == -1).all()
    assert np.isneginf(masked[HEAD_LOG_PROBS_KEY]).all()
    assert set(pack([truncated], 8, rows=1, centered=True)) == set(masked)
    assert set(pack([truncated, headless], 8, rows=2)) >= {HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY}
    np.testing.assert_array_equal(pack([session(**HEAD)], 8, rows=1, centered=True)[HEAD_IDS_KEY],
                                  packed[HEAD_IDS_KEY])
    massless = session(2, head_ids=((-1,) * 3,) * 2, head_log_probs=((-np.inf,) * 3,) * 2)
    for sessions in ([truncated, headless], [headless], [massless]):
        with pytest.raises(ValueError):
            pack(sessions, 8, rows=2, centered=True)
    for untrained in ([], [session(3, Status.TRUNCATED)]):
        assert HEAD_IDS_KEY not in pack(untrained, 8, rows=2, centered=True)
    for wrong in ({name: held[:1] for name, held in HEAD.items()},
                  {**HEAD, "head_log_probs": ((-0.25, -1.5, -2.0), HEAD["head_log_probs"][1])}):
        with pytest.raises(ValueError):
            session(**wrong)


# --- what a run centering its scores admits ------------------------------------

CENTERING = GRPOObjective(CausalTransformer(
    vocab_size=32, output_vocab=16, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
    max_seq_len=16, dtype="float32"), 7, score_centering=True)
"""A policy that centers its scores, its head 16 columns of its 32 ids."""


def headed(rows: int, *sessions: Session) -> dict[str, np.ndarray]:
    """`rows` rows of `sessions`, one holding heads a row by default, each trained id's advantage 1."""
    packed = pack(list(sessions) or [session(at, **HEAD) for at in range(rows)], 8, rows=rows)
    return {**{key: np.array(value) for key, value in packed.items()},
            ADVANTAGES_KEY: np.ones_like(packed[ADVANTAGES_KEY])}


def with_entry(batch, key: str, value) -> dict[str, np.ndarray]:
    """`batch`, the second head entry of its first sampled id `value`."""
    altered = np.array(batch[key])
    row, column = (side[0] for side in np.nonzero(batch[RESPONSE_MASK_KEY]))
    altered[row, column, 1] = value
    return {**batch, key: altered}


@pytest.mark.parametrize("handed", [True, False], ids=["handed to it", "made by its rollout"])
def test_a_run_centering_its_scores_refuses_a_batch_trained_on_ids_of_no_head(handed):
    """A run centering its scores, its batch handed to it whole or made by any rollout of its own, trains
    where every trained call recorded its sampler's head, an entry of a named id at -inf among them, and
    refuses headless ids, a pack of no head columns, an entry at NaN or +inf (rows 17793, 17838) and an id
    past its head's columns (`output_vocab`, row 18750); a PPO objective and a distillation admit as the
    objective they wrap."""
    rows = jax.device_count()
    batch = headed(rows)
    refused = [headed(rows, session(0, **HEAD), session(1)), pack([], 8, rows=rows),
               *(with_entry(batch, HEAD_LOG_PROBS_KEY, value) for value in (np.nan, np.inf)),
               with_entry(batch, HEAD_IDS_KEY, 16)]

    def run(packed) -> int:
        rollout = None if handed else lambda policy, batch, key, *, objective: packed
        return int(trainer_of(CENTERING, rollout).fit(packed, steps=1).step)

    assert run(with_entry(batch, HEAD_LOG_PROBS_KEY, -np.inf)) == 1
    for packed in refused:
        with pytest.raises(ValueError):
            run(packed)
    head = functools.partial(TinyHead, vocab_size=16)
    for wrapped in (PPOObjective(head(), 7, critic=ValueHead(head()), score_centering=True),
                    DistillationObjective(GRPOObjective(head(), 7, score_centering=True),
                                          GRPOObjective(head(), 7))):
        wrapped.check(batch)
        with pytest.raises(ValueError):
            wrapped.check(refused[0])


def assembled(batch):
    assert isinstance(batch[IDS_KEY], Tracer), "a device step ran outside the compiled step"
    shape = (*batch[RESPONSE_MASK_KEY].shape, 3)
    return {**batch, HEAD_IDS_KEY: jnp.broadcast_to(jnp.asarray([3, 5, -1], jnp.int32), shape),
            HEAD_LOG_PROBS_KEY: jnp.broadcast_to(jnp.asarray([-0.25, -1.5, -jnp.inf], jnp.float32), shape)}


def flagged(batch, column=HEAD_IDS_KEY, value=16):
    batch = dict(batch)
    bad = batch.pop("flag")[:, None, None] != 0
    return {**batch, column: jnp.where(bad, value, batch[column])}


CHANGES = {
    "heads assembled": assembled,
    "sentinels": functools.partial(flagged, column=DISTILLED_SUPPORT_KEY, value=-1),
    "teacher removed": lambda batch: {**batch, **{key: batch[key][..., :0]
                                                 for key in (DISTILLED_SUPPORT_KEY, TEACHER_LOG_PROBS_KEY)}},
    "an id past the head": lambda batch: {**batch, HEAD_IDS_KEY: batch[HEAD_IDS_KEY].at[..., 0].set(16)},
    "a probability of nan": lambda batch: {
        **batch, HEAD_LOG_PROBS_KEY: batch[HEAD_LOG_PROBS_KEY].at[..., 0].set(jnp.nan)},
    "no mass": lambda batch: {
        **batch, HEAD_LOG_PROBS_KEY: jnp.full_like(batch[HEAD_LOG_PROBS_KEY], -jnp.inf)},
    "no heads": lambda batch: {name: value for name, value in batch.items() if name != HEAD_IDS_KEY},
    "flagged rows": flagged,
}


class Changed(DeviceStep):
    """A batch changed on the device as `CHANGES` names it."""

    def __init__(self, change: str):
        self.change = change

    def __call__(self, batch):
        return CHANGES[self.change](batch)


@pytest.mark.parametrize("handed", [True, False], ids=["handed to it", "made by its rollout"])
def test_a_run_admits_the_batch_its_device_steps_make(handed):
    """A pipeline ending in a `DeviceStep` trains on the heads it assembles in the compiled step alone, and is
    refused where it leaves an id past the head, a NaN, no mass or no heads, or its source holds a token past
    the vocabulary (row 18751), before the run's observer or its cooldown's validation sees the step (rows
    18804, 19092), at whatever interval it logs."""
    rows = jax.device_count()
    batch, observed = headed(rows), []
    headless = {name: value for name, value in batch.items()
                if name not in (HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY)}
    past = {**headless, IDS_KEY: np.array(headless[IDS_KEY])}
    past[IDS_KEY][0, 0] = 32

    def run(source, change: str, made=None, **settings):
        columns = {name: np.concatenate([value, value]) for name, value in source.items()}
        given = source if made is None else made
        rollout = None if handed else lambda policy, batch, key, *, objective: given
        optimizer = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)
        trainer = Trainer(CENTERING, optimizer, key=jax.random.key(0), tracker=settings.pop("tracker", None),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1), rollout=rollout))
        return trainer.fit(Pipeline(Memory(columns)).repeat().batch(rows).map(Changed(change)),
                           **{"steps": 3, "log_every": 3, "eval_every": 100, **settings})

    assert int(run(headless, "heads assembled").step) == 3
    for source, change, made in (
            *((batch, change, None) for change in ("an id past the head", "a probability of nan", "no mass",
                                                   "no heads")),
            (past if handed else headless, "heads assembled", past)):
        with pytest.raises(ValueError):
            run(source, change, made, observe=Observe(1, lambda state: observed.append(int(state.step))))
        assert observed == [], change
    if not handed:
        return
    tracker = RecordingTracker()
    twice = {name: np.concatenate([value, value]) for name, value in batch.items()}
    validation = {"val": {PROMPT_KEY: batch[IDS_KEY], LENGTH_KEY: np.full(rows, 4, np.int32)}}
    flags = np.repeat(np.asarray([0, 1, 0, 1], np.int32), rows)
    with pytest.raises(ValueError):
        run({**twice, "flag": flags[:2 * rows]}, "flagged rows", steps=2, log_every=1, tracker=tracker,
            cooldowns=Cooldowns(at=(1,), length=1), validation=validation)
    assert any(step == 1 for step, _ in tracker.scalars), tracker.scalars
    assert not any(name.startswith("cooldown/") for _, scalars in tracker.scalars for name in scalars)


def stepping(batch, *, change: str | None = "flagged rows", objective=CENTERING, **settings):
    """A trainer of `objective` on one device, its batches made by a device step of `change`, its placed state
    and its compiled step."""
    trainer = trainer_of(objective, mesh=MeshSpec().build(jax.devices()[:1]), **settings)
    if change is not None:
        trainer.phase_passes.read(((Changed(change),),))
    state = trainer.place()[0]
    return trainer, state, trainer.compile(state, batch)


def filled(state) -> int:
    return 0 if state.accumulation is None else int(state.accumulation.fill)


@pytest.mark.parametrize(("settings", "splits"), [
    ({}, (1,)), ({}, (2,)), ({"layout": Layout(min_shard=1, host=("variables",))}, (2, 4)),
    ({"accumulation": 2}, (1,)), ({"accumulation": 2}, (2,)),
], ids=["whole", "in parts", "in parts, its variables a host's", "a window of two",
        "a window of two in parts"])
def test_a_step_refusing_its_batch_leaves_the_state_as_it_found_it(settings, splits):
    """A batch a device step corrupts in one row, a step's last part, moves no weight, step, microstep or
    window's fill, whether the step reads it whole, in parts, over a host's variables or commits a window
    apart (rows 18804, 18945: two splits of one objective took one another's preparation), and the good batch
    after it goes on from there, the host reading no count of its window (row 18940)."""
    assert_refusal(headed(4), CENTERING, "flagged rows", settings, splits)


@pytest.mark.parametrize("layout", [ONE_SHARD, Layout(min_shard=1, host=("variables",))],
                         ids=["device", "host"])
def test_a_last_parts_empty_teacher_rejects_the_whole_step_until_decay(layout):
    """Only the last part loses its teacher. Earlier parts must leave no partial gradient behind."""
    old = np.zeros((3, 12), np.float32)
    batch = {**_distilled_batch(0), OLD_LOG_PROBS_KEY: old, BEHAVIOR_LOG_PROBS_KEY: old}
    objective = GRPOObjective(TinyHead(vocab_size=16), 11, oprd_lambda=0.5, oprd_decay_steps=2)
    # A single host forward runs inline. Its cached verdict must not replace a split step's.
    if layout.host:
        for parts in (1, 3):
            _, state, step = stepping(batch, change=None, objective=objective, split=parts, layout=layout)
            assert int(step(state, batch)[0].updates) == 1
    assert_refusal(batch, objective, "sentinels", {"layout": layout}, (3,), expired=True)


def assert_refusal(batch, objective, change, settings, splits, *, expired=False):
    rows = len(batch[IDS_KEY])
    good = {**batch, "flag": np.zeros(rows, np.int32)}
    bad = {**good, "flag": (np.arange(rows) == rows - 1).astype(np.int32)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(WindowCount, "read", lambda *_: pytest.fail("the host read its window's count"))
        for split in splits:
            _, state, step = stepping(good, change=change, objective=objective, split=split, **settings)
            window = split * settings.get("accumulation", 1)
            for at, batch in enumerate((good, bad, good, bad) if expired else (good, bad, good), 1):
                before = jax.tree.map(np.array, state.variables["params"])
                clocks = int(state.step), int(state.microstep), filled(state), int(state.updates)
                state, _, _, _, accepted, committed = step(state, batch)
                expected = batch is good or (expired and clocks[3] >= objective.oprd_decay_steps)
                assert (bool(committed.admitted), bool(accepted)) == (expected,) * 2, at
                same = jax.tree.leaves(jax.tree.map(lambda held, now: np.array_equal(held, now), before,
                                                    state.variables["params"]))
                if not expected:
                    assert all(same) and clocks == (int(state.step), int(state.microstep), filled(state),
                                                    int(state.updates))
                    continue
                parts = clocks[1] + split
                assert (int(state.microstep), filled(state)) == (parts, parts % window)
                assert int(state.updates) == parts // window == clocks[3] + int(committed.count)
                assert int(state.step) == clocks[0] + 1
                assert all(same) is (int(committed.count) == 0)


def test_a_window_resumed_part_full_closes_within_a_step_and_its_plan_holds_every_part():
    """A step of two parts whose window of four was resumed at three closes on its first part and leaves its
    second in the next; and its plan charges each program the parts prepared beside it: the step's own and
    the window's commit hold them, the preparation none (row 18942), which reads a column the step never
    does (row 18946)."""
    good = {**headed(4), "flag": np.zeros(4, np.int32)}
    trainer, state, step = stepping(good, split=2, accumulation=2)
    state = step(state, good)[0]
    state = dataclasses.replace(state, accumulation=dataclasses.replace(
        state.accumulation, fill=jnp.asarray(3, state.accumulation.fill.dtype)))
    state, *_, committed = step(state, good)
    assert (int(committed.count), filled(state)) == (1, 1)

    planned, charged = trainer._compiled.planned, {}
    fits, parts = planning.step_fits_admitted, planned.candidate.prepared_live

    def charging(executable, mesh, held=0, built=0, *, placed=True):
        charged[id(executable)] = (held, built)
        return fits(executable, mesh, held, built, placed=placed)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(planning, "step_fits_admitted", charging)
        planned.fits(trainer.device_mesh, 1000, 200)
    assert parts > 0
    assert (charged[id(planned.commit.executable)], charged[id(planned.prepare.executable)]) == (
        (1000 + parts, 200), (1000, 0))
    signature = batch_signature(good)
    read = signature[0].unflatten(step_reads(planned.executable, signature,
                                             prepare=planned.prepare.executable))
    assert read["flag"] is True


def test_an_inspected_step_and_an_ordinary_one_share_a_window():
    """Steps sampled by an inspection, which commit a window within them, and ordinary ones, which commit it
    apart, fill and close one window of two in any order."""
    batch = headed(4)
    _, state, step = stepping(batch, change=None, accumulation=2, inspection=Inspection(every=2))
    seen = []
    for sampled in (True, False, False, True, False):
        state, *_, committed = step(state, batch, sampled=sampled)
        seen.append((int(committed.count), filled(state)))
    assert seen == [(0, 1), (1, 0), (0, 1), (1, 0), (0, 1)]


def test_a_compiled_step_admits_the_batches_it_is_compiled_on_and_handed():
    """`Trainer.compile` and the step it returns refuse a batch whose sampled ids hold no head, and compile on
    a batch's shapes alone (row 17832)."""
    batch = headed(4)
    headless = {**batch, HEAD_IDS_KEY: np.full_like(batch[HEAD_IDS_KEY], -1)}
    trainer, state, step = stepping(batch, change=None)
    for refused in (lambda: trainer.compile(state, headless), lambda: step(state, headless)):
        with pytest.raises(ValueError):
            refused()
    trainer.compile(state, jax.eval_shape(lambda: batch))
