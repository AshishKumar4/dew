"""GRPO: the rollouts a run draws and packs, its step's loss against its formula written out over the policy's
full logits (verl 0.9's `compute_policy_loss_vanilla` at `clip_ratio` 0.2 and `clip_ratio_c` 3.0, and its k3
KL), a head read at a few columns a token over a mesh, and what a run centering its scores admits."""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from learning_gate import assert_learns
from model_support import TINY_DECODER
from reference_error import assert_as_exact, assert_computes_the_oracle, assert_rows_near, dew_path
from rl_support import TinyHead
from scenario_contract import held_out_measures
from test_scenario_learning import LOW, counted

from dew.batch import LOOP_PASSES
from dew.data.dataset import Loader, replayed
from dew.data.prompts import INFO_KEY, LENGTH_KEY, PROMPT_KEY, SOURCE_KEY, TRUTH_KEY, _utf8
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.progress import Progress
from dew.nn.protocols import OutputTable
from dew.objectives.base import Step
from dew.objectives.lm.chunked import (
    centered_score_loss,
    logits_centered_score_loss,
    logits_oprd_surrogate_loss,
    logits_support_log_probs,
    oprd_surrogate_loss,
    support_log_probs,
)
from dew.objectives.rl import GRPOObjective, PPOObjective, RolloutScheduler
from dew.objectives.rl.scheduler import scored_rows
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
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Layout, MeshSpec, Trainer

# --- the objective -------------------------------------------------------------


ONE_SHARD = Layout(min_shard=1, tolerance=1.0)


def trainer_of(objective, rollout=None, *, rate=0.1, mesh=None, split="auto", accumulation=1,
               layout=ONE_SHARD, **settings) -> Trainer:
    return Trainer(objective, optax.sgd(rate), key=jax.random.key(0), split=split, accumulation=accumulation,
                   mesh=MeshSpec() if mesh is None else mesh, layout=layout, rollout=rollout, **settings)


def scored_as(objective, state, packed, **subtree) -> np.ndarray:
    """`packed`'s rows' likelihoods under `state`'s weights at the progress `objective`'s loss reads."""
    return scored_rows(objective, state.variables, packed, Progress(state.updates), **subtree)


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
                                          rollout=rollout)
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


# --- media beside split tokens, and a sparse observer ---------------------------


# --- packed sessions -----------------------------------------------------------


# --- what a run centering its scores admits ------------------------------------
