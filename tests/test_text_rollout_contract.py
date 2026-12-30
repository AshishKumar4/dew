"""Cached actions, padding and policy likelihoods on real small decoders.

Each likelihood a generation records, cached and padded, is on par with a
fresh full forward over its row's unpadded tokens from that forward's float64
evaluation over drawn prompts and keys (check 1, tests/reference_error.py).
The raw model's likelihoods are held over every draw. A policy's, which read
its top-k support, and a comparison of two generations' tokens hold over draws
whose steps clear MARGIN at the policy's cutoff, so the float64 forward keeps
the support and the tokens the float32 one kept; the selection at a near tie is
the sampler's, and the logits it reads are the raw likelihoods'. What is one
computation, or a token,
is held exactly.
"""

import dataclasses
import functools
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from arm_arithmetic import summed_as_run
from flax import linen as nn
from model_support import decoder, float64_twin, initialized
from reference_error import as_given, assert_as_exact, widened
from rl_support import clipped_surrogate, prompt_inputs
from test_mixers import KIND_FIELDS, tiny

from dew.data.dataset import Loader
from dew.distributed.batches import split_fields
from dew.inference import TextGeneration
from dew.nn.progress import END, Progress, progressed
from dew.objectives.rl import GRPOObjective, RolloutScheduler
from dew.objectives.rl.episodes import EpisodeStatus, Observation
from dew.registry import mixers
from dew.sampling import Sampling, generate
from dew.training import Trainer, TrainerAdvanced

ROWS = 16
"""A draw's prompts."""
MARGIN = 1e-4
"""The least gap a draw admits between the scores either side of a policy's cutoff, the top-k's last
and the first outside it, or the two largest under greedy decoding: past it a float64 forward keeps
the tokens the float32 policy kept."""
SEEDS = {'attention cache capacity': 32, 'attention cached scores raw': 8,
         'dex mid-anneal scores raw': 16, 'dex mid-anneal scores policy': 16,
         'attention cached scores policy': 16, 'attention perplexity': 16, 'attention positions': 16,
         'attention rescored generation': 8, 'greedy padded generation': 32, 'mla cache capacity': 8,
         'mla cached scores raw': 8, 'mla cached scores policy': 64, 'mla positions': 8,
         'mla rescored generation': 8, 'recurrent cache capacity': 32, 'recurrent cached scores raw': 64,
         'recurrent cached scores policy': 64, 'recurrent perplexity': 64, 'recurrent positions': 64,
         'recurrent rescored generation': 64, 'sampled padded generation': 32, 'trainer update': 32,
         'attention registered scores raw': 16, 'attention registered scores policy': 16,
         'block_sparse_attention registered scores raw': 8,
         'block_sparse_attention registered scores policy': 8,
         'deepseek_v4 registered scores raw': 16, 'deepseek_v4 registered scores policy': 16,
         'gated_delta_net registered scores raw': 32, 'gated_delta_net registered scores policy': 64,
         'kimi_delta_attention registered scores raw': 8,
         'kimi_delta_attention registered scores policy': 8,
         'kpool_sparse_attention registered scores raw': 8,
         'kpool_sparse_attention registered scores policy': 32,
         'lightning_attention registered scores raw': 8, 'lightning_attention registered scores policy': 8,
         'llama4 registered scores raw': 8,
         'llama4 registered scores policy': 16, 'mamba registered scores raw': 8,
         'mamba registered scores policy': 16, 'mamba2 registered scores raw': 8,
         'mamba2 registered scores policy': 8, 'mamba3 registered scores raw': 32,
         'mamba3 registered scores policy': 64, 'memory registered scores raw': 8,
         'memory registered scores policy': 32, 'mla registered scores raw': 16,
         'mla registered scores policy': 16, 'mlp registered scores raw': 8,
         'mlp registered scores policy': 16, 'parallel registered scores raw': 8,
         'parallel registered scores policy': 8, 'qsa_attention registered scores raw': 8,
         'qsa_attention registered scores policy': 8, 'short_conv registered scores raw': 16,
         'short_conv registered scores policy': 32}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada): by the reference
compared with itself, but Kimi delta attention's two registered-score sites, sized paired (`seeds_for` with
the site's Dew arm, ledger 2889), whose reference alone resolves at 512 and 64."""


def prompts():
    return {"prompt": np.array([[0, 0, 1, 2], [3, 4, 5, 6]], np.int32),
            "prompt_length": np.array([2, 4], np.int32),
            "data_source": np.array([[97], [98]], np.int32),
            "ground_truth": np.array([[49], [50]], np.int32),
            "extra_info": np.zeros((2, 1), np.int32)}


def drawn_prompts(seed: int, attempt: int, vocab: int, *, width: int = 4, shortest: int = 1):
    """ROWS left-padded prompts of `width`, each of a drawn length from `shortest` and drawn tokens."""
    rng = np.random.default_rng([0x7E, seed, attempt])
    lengths = rng.integers(shortest, width + 1, ROWS).astype(np.int32)
    prompt = rng.integers(0, vocab, (ROWS, width)).astype(np.int32)
    prompt[np.arange(width)[None, :] < (width - lengths)[:, None]] = 0
    return prompt, lengths


@functools.cache
def forward(model):
    """`model`'s forward, one compiled program a model (equal clones share it), so every seed, attempt and
    row reuses its compile."""
    return jax.jit(model.apply)


def _right_padded(model, params, contexts, width: int, positions=None, progress: Progress = END):
    """One full forward over `contexts`, a row each, right-padded to `width`, at `positions` where given
    (a row each, continued past the row's end): a causal model reads no padding at a real position."""
    rows = np.zeros((len(contexts), width), np.int32)
    for row, context in enumerate(contexts):
        rows[row, :len(context)] = context
    extra = {}
    if positions is not None:
        placed = np.asarray(positions)
        extra["positions"] = jnp.asarray(np.stack([
            np.concatenate([placed[row, :len(context)],
                            placed[row, len(context) - 1] + np.arange(1, width - len(context) + 1)])
            for row, context in enumerate(contexts)]))
    return forward(model)(params, jnp.asarray(rows), **extra, **progressed(model, progress))


def row_logits(model, params, prompt, lengths, tokens, positions=None, progress: Progress = END):
    """Each row's logits for its drawn `tokens`, from full forwards over every row's unpadded tokens,
    right-padded as a learner scores a batch of rollouts, at `positions` where given (a row each, the
    prompt's and the tokens', continued past the row's end), each at the run's `progress`: a step's
    reference at the shapes the step computes (ledger 1543, the gate's ruling). The first token's are a
    forward over the prompts alone at the prompt batch's width, the shapes the cached prefill computes
    them at, so a GPU picks each product's kernel as it does there; each later token's, step `s`'s, a
    forward of its own over each prompt and the `s` tokens drawn before it, at the width
    (`prompt + s`) the step's attention reads, where one forward at the longest row would compute every
    step's products at that one row count, which a GPU's kernel rounds apart by M (row 1543: kpool's
    decode at 1.35 and 1.26 on an A100, a float32 dot's error 1.5e-7 to 4.1e-7 at K=512 by the rows
    cuBLAS's kernel takes). In the model's dtype: an array a row, a step each."""
    width, lengths = prompt.shape[1], np.asarray(lengths)
    prompts = [prompt[row, width - length:] for row, length in enumerate(lengths)]
    first = _right_padded(model, params, prompts, width, positions, progress)
    steps = [first]
    for step in range(1, tokens.shape[1]):
        contexts = [np.concatenate([alone, tokens[row, :step]]) for row, alone in enumerate(prompts)]
        steps.append(_right_padded(model, params, contexts, width + step, positions, progress))
    return [jnp.concatenate([held[row, length - 1 + step:length + step]
                             for step, held in enumerate(steps)])
            for row, length in enumerate(lengths)]


def policy_scores(model, params, prompt, lengths, tokens, sampling, positions=None,
                  progress: Progress = END) -> dict:
    """Each drawn token's log probability under the raw model (`raw`) and, for a sampled policy, under
    the policy that drew it, its temperature and top-k (`behavior`), from `row_logits`."""
    found = {"raw": []} | ({"behavior": []} if sampling.temperature else {})
    for logits, picked in zip(row_logits(model, params, prompt, lengths, tokens, positions, progress),
                              jnp.asarray(tokens)[..., None], strict=True):
        found["raw"].append(jnp.take_along_axis(jax.nn.log_softmax(logits), picked, -1)[:, 0])
        if sampling.temperature:
            scores = logits / sampling.temperature
            cutoff = jnp.sort(scores, -1)[:, -sampling.top_k][:, None]
            policy = jax.nn.log_softmax(jnp.where(scores >= cutoff, scores, -jnp.inf))
            found["behavior"].append(jnp.take_along_axis(policy, picked, -1)[:, 0])
    return {name: jnp.stack(values) for name, values in found.items()}


def cutoff_gaps(model, params, prompt, lengths, tokens, sampling, positions=None,
                progress: Progress = END) -> np.ndarray:
    """Each drawn step's gap between the scores either side of its policy's cutoff, `[rows, steps]`."""
    kept = sampling.top_k if sampling.temperature else 1
    gaps = []
    for logits in row_logits(model, params, prompt, lengths, tokens, positions, progress):
        scores = np.sort(np.asarray(logits / (sampling.temperature or 1)), -1)[:, ::-1]
        gaps.append(scores[:, kept - 1] - scores[:, kept])
    return np.stack(gaps)


def clears_margin(model, params, prompt, lengths, tokens, sampling, positions=None,
                  progress: Progress = END) -> bool:
    """Whether every drawn step's scores clear MARGIN at its policy's cutoff."""
    gaps = cutoff_gaps(model, params, prompt, lengths, tokens, sampling, positions, progress)
    return bool(np.min(gaps) > MARGIN)


def generation_draw(model, params, sampling, steps: int, *, margin: bool, progress: Progress = END,
                    **prompt_shape):
    """Check 1's draw of drawn prompts, a key and the tokens `generate` draws from them: with `margin`,
    the first of the seed's attempts whose steps clear MARGIN. Drawn in the arithmetic its arms replay it in
    (`summed_as_run`), so `generated` draws the same tokens bit for bit: drawn in the suite's wide arithmetic,
    a step's log probabilities 3e-6 apart from the arm's flipped a sampled token at a near tie (train 1000's
    return of a Mamba-3 head, its mamba3 registered cell's row 15)."""
    def draw(seed):
        for attempt in range(64 if margin else 1):
            prompt, lengths = drawn_prompts(seed, attempt, int(model.vocab_size), **prompt_shape)
            key = jax.random.key_data(jax.random.fold_in(jax.random.key(seed), attempt))
            inputs = prompt_inputs({"prompt": prompt, "prompt_length": lengths})
            with summed_as_run():
                result = generate(model, params, inputs, steps, key=jax.random.wrap_key_data(key),
                                  sampling=sampling, progress=progress)
                tokens = np.asarray(result.tokens)[:, prompt.shape[1]:]
                cleared = not margin or clears_margin(model, params, prompt, lengths, tokens, sampling,
                                                      progress=progress)
            if cleared:
                return prompt, lengths, np.asarray(key), tokens
        raise AssertionError(f"no draw of seed {seed} clears MARGIN")
    return draw


def only(name: str, run):
    """`run`'s leaf `name` alone."""
    return as_given(lambda *draw: {name: run(*draw)[name]})


def generated(model, params, sampling, steps: int, progress: Progress = END):
    """The generation's own recorded likelihoods of a draw, its tokens the draw's, bit for bit."""
    def run(prompt, lengths, key, tokens):
        result = generate(model, params, prompt_inputs({"prompt": prompt, "prompt_length": lengths}), steps,
                          key=jax.random.wrap_key_data(key), sampling=sampling, progress=progress)
        np.testing.assert_array_equal(np.asarray(result.tokens)[:, prompt.shape[1]:], tokens)
        np.testing.assert_array_equal(result.lengths, np.full(len(prompt), steps))
        np.testing.assert_array_equal(result.terminated, np.zeros(len(prompt), bool))
        if not sampling.temperature:
            # A greedy policy's choice is certain.
            np.testing.assert_array_equal(result.behavior_log_probs, 0)
        return {"raw": result.raw_log_probs} | ({"behavior": result.behavior_log_probs}
                                                if sampling.temperature else {})
    return run


def scored(model, params, sampling, dtype=None, progress: Progress = END):
    """`policy_scores` of a draw's tokens, the model computing at `dtype` where given, on its
    parameters widened to it under x64: a draw's reference, and at float64 its truth. The model and its
    parameters are fixed once, so only the draw goes through."""
    if dtype is not None:
        twin = float64_twin(model) if dtype == "float64" else model.clone(dtype=dtype)
        model, params = twin, widened(params)

    def run(prompt, lengths, key, tokens):
        with jax.enable_x64(new_val=True) if dtype is not None else nullcontext():
            return policy_scores(model, params, prompt, lengths, tokens, sampling, progress=progress)
    return run


def assert_generation_scores_as_full_forwards(model, label: str, *, params=None, seeds=SEEDS,
                                              steps: int = 3, progress: Progress = END) -> None:
    """Check 1: a left-padded batch drawn through the cache scores each drawn token, under the raw
    model over every draw (`{label} raw`) and under the top-k policy that drew it over draws whose
    steps clear MARGIN (`{label} policy`), on par with a fresh full forward over that row's unpadded
    tokens, from its float64 twin's evaluation (`float64_twin`), over drawn prompts and keys: over
    `params`, a fresh initialization where none are given, at the `seeds` declared for each label, the
    generation and the forwards at the run's `progress`."""
    if params is None:
        params = initialized(model)
    sampling = Sampling(temperature=0.7, top_k=5)
    for leaf, margin in (("raw", False), ("behavior", True)):
        name = f"{label} {'raw' if leaf == 'raw' else 'policy'}"
        assert_as_exact(only(leaf, generated(model, params, sampling, steps, progress)),
                        only(leaf, scored(model, params, sampling, progress=progress)),
                        generation_draw(model, params, sampling, steps, margin=margin, progress=progress),
                        name, seeds=seeds[name],
                        truth_fn=only(leaf, scored(model, params, sampling, "float64", progress)))


@pytest.mark.parametrize("kind", ["mamba3"])
def test_every_registered_mixer_draws_padded_rows_as_their_unpadded_full_forwards_score(kind):
    """A registry's mixer whose draws went red in CI (Nov 6 to Dec 3), Mamba-3, in a decoder of its own: a
    left-padded batch drawn through the
    cache scores each drawn token, under the raw model and under the top-k policy that drew it, on par
    with a fresh full forward over that row's unpadded tokens
    (`assert_generation_scores_as_full_forwards`)."""
    fields, overrides = KIND_FIELDS.get(kind, ({}, {}))
    model = tiny(mixer=mixers.build(kind, **fields), dtype="float32", **overrides)
    assert_generation_scores_as_full_forwards(model, f"{kind} registered scores")


def session_chain(result, key: str, session: int) -> np.ndarray:
    """`result[key]` along session `session`'s chain as its packed row holds it: the documents its last
    token's document continues (`fork_parents`, a prompt its group shares), then that document."""
    rows, columns = np.nonzero(result["session_index"] == session)
    row, documents = rows[0], result["text_segment_ids"][rows[0]]
    parents = result.get("fork_parents")
    chain, document = [], documents[columns[-1]]
    while document:
        chain.insert(0, np.asarray(result[key][row])[documents == document])
        document = 0 if parents is None else parents[row][document - 1]
    return np.concatenate(chain)


def test_eos_counts_as_action_and_reward_excludes_eos_and_padding():
    model = decoder()
    objective = GRPOObjective(model, seq_len=7)
    params = nn.unbox(objective.init(jax.random.key(0)))
    batch = prompts()
    plain = generate(model, params, prompt_inputs(batch), 4, key=jax.random.key(1),
                     sampling=Sampling(temperature=0))
    eos = int(plain.tokens[0, 4])
    seen = []

    def reward(completion, record):
        seen.append((record.data_source, completion, record.ground_truth, record.extra_info))
        return float(len(completion))

    rollout = RolloutScheduler.sampled(objective, reward, groups=2, max_new_tokens=4,
                                       sampling=Sampling(temperature=0, eos_token_ids=eos, pad_token_id=12))
    result = rollout(SimpleNamespace(variables=params, step=0, updates=0), batch, jax.random.key(1),
                     objective=objective)
    assert seen[:2] == [("a", "", "1", "")] * 2
    for index, (_, text, _, _) in enumerate(seen):
        chain = session_chain(result, "input_ids", index)
        mask = session_chain(result, "response_mask", index) != 0
        width = int(batch["prompt_length"][index // 2])
        np.testing.assert_array_equal(chain[:width], batch["prompt"][index // 2, 4 - width:])
        assert not mask[:width].any() and mask[width:].all()
        # The mask counts EOS as an action; the reward text stops before it.
        actions = chain[width:]
        count = len(actions) - int(actions[-1] == eos)
        assert text == " ".join(str(token) for token in actions[:count])
        np.testing.assert_array_equal(session_chain(result, "behavior_log_probs", index), 0)
        old = session_chain(result, "old_log_probs", index)
        assert np.all(old[~mask] == 0) and np.all(old[mask] < 0)
    for index in (0, 1):
        actions = result["input_ids"][(result["session_index"] == index) & (result["response_mask"] != 0)]
        np.testing.assert_array_equal(actions, [eos])


def test_real_trainer_update_matches_raw_policy_ratio_with_behavior_recorded():
    """The trainer's one SGD step from a rollout is on par with the step of the raw policy ratio's
    clipped surrogate taken by hand over the same rollout, from its float64 evaluation over drawn
    keys (check 1); the rollout records a top-k behavior apart from the raw policy, and the step
    moves the parameters. The run's own first step, its rollout drawn inside `fit`, is the compiled
    step's over the drawn rollout, bit for bit."""
    model = decoder()
    params = initialized(model)
    objective = GRPOObjective(model, seq_len=7, variables=params)
    rollout = RolloutScheduler.sampled(
        objective, lambda text, record: float(sum(map(int, text.split()))),
        groups=2, max_new_tokens=4, sampling=Sampling(temperature=1.2, top_k=7))
    repeats = max(1, jax.device_count() // 2)
    batch = {name: np.tile(value, (repeats,) + (1,) * (value.ndim - 1))
             for name, value in prompts().items()}
    rows = len(batch["prompt"])

    def rolled_from(key):
        run_key = jax.random.split(key)[1]
        rollout_key = jax.random.fold_in(jax.random.fold_in(run_key, 0), 1)
        return rollout(SimpleNamespace(variables=params, step=0, updates=0), batch, rollout_key,
                       objective=objective)

    def draw(seed):
        """A key and the rollout the trainer's first step takes from it, realized once, in float32."""
        key = np.asarray(jax.random.key_data(jax.random.fold_in(jax.random.key(5), seed)))
        return key, rolled_from(jax.random.wrap_key_data(key))

    def fitted(key):
        """The trainer's first step as a run takes it, its rollout its own, drawn from `key`."""
        data = Loader(train=lambda partition: iter([batch]), val=None, records=rows, batch=rows)
        trainer = Trainer(objective, optax.sgd(0.01), key=jax.random.wrap_key_data(key),
                          advanced=TrainerAdvanced(rollout=rollout))
        state = trainer.fit(data, steps=1, log_every=1, checkpoint_every=None)
        assert int(state.step) == 1
        return state.variables

    # The trainer's step, compiled once for a rollout's batch, which each draw's rollout steps from a
    # fresh state the step consumes: one program for every draw (ledger 2157), the run's own first
    # step the same to the bit (below).
    stepper = Trainer(objective, optax.sgd(0.01), key=jax.random.key(0),
                      advanced=TrainerAdvanced(rollout=rollout))
    step = stepper.compile(stepper.place()[0], split_fields(rolled_from(jax.random.key(5)))[0])

    @as_given
    def trained(key, rolled):
        return step(stepper.place()[0], split_fields(rolled)[0])[0].variables

    def by_hand(dtype=None):
        if dtype is None:
            step = stepped(objective)
            return as_given(lambda key, rolled: step(params, rolled))
        weights = widened(params)
        # Built under x64, as it computes, so nothing it holds narrows to float32.
        with jax.enable_x64(new_val=True):
            wide = stepped(GRPOObjective(model.clone(dtype=dtype), seq_len=7, variables=weights))

        def run(key, rolled):
            with jax.enable_x64(new_val=True):
                return wide(weights, widened(rolled))
        return as_given(run)

    def stepped(objective):
        """The raw policy ratio's SGD step by hand, one compiled program over a rollout's device fields,
        where op by op its 65 calls took 107 s of the test (row 7447)."""
        @jax.jit
        def step(params, placed):
            def raw_policy_loss(p):
                policy = objective.packed_log_probs(p, placed)
                return clipped_surrogate(policy - placed["old_log_probs"], placed["advantages"],
                                         placed["response_mask"])[0]

            loss, grads = jax.value_and_grad(raw_policy_loss)(params)
            return loss, jax.tree.map(lambda p, g: p - 0.01 * g, params, grads)

        def run(params, rolled):
            loss, moved = step(params, split_fields(rolled)[0])
            assert np.isfinite(loss)
            return moved
        return run

    rolled = rolled_from(jax.random.key(5))
    assert np.any(rolled["advantages"] != 0)
    assert not np.array_equal(rolled["old_log_probs"], rolled["behavior_log_probs"])
    assert_as_exact(trained, by_hand(), draw, "trainer update", seeds=SEEDS['trainer update'],
                    truth_fn=by_hand("float64"))
    key, first = draw(0)
    moved = fitted(key)
    assert all(np.array_equal(run, compiled) for run, compiled in zip(
        jax.tree.leaves(moved), jax.tree.leaves(trained(key, first)), strict=True))
    assert any(not np.array_equal(old, new)
               for old, new in zip(jax.tree.leaves(params), jax.tree.leaves(moved), strict=True))


class Answered:
    """An environment whose episode ends on the first action the policy finishes."""

    def reset(self):
        return Observation((1, 2))

    def step(self, action):
        return Observation((), EpisodeStatus.COMPLETED, " ".join(map(str, action.tokens)))


@contextmanager
def answered(identity):
    yield Answered()


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("declared", [True, False], ids=["scheduler", "custom"])
@pytest.mark.parametrize("reward_kl", [0.0, 0.5])
def test_a_rollout_copies_the_average_onto_its_devices_only_where_it_reads_the_reference(reward_kl, declared):
    """A GRPO run whose state its step's device does not hold (on another device, as a host run keeps it on
    its CPU companion): its rollout copies onto that device, and admits beside what it holds, the variables
    always and the average (`TrainState.ema`, the frozen reference) where it reads it: the scheduler's where
    its reward pays the reward-side reference penalty (`RolloutScheduler.reads_reference`, `reward_kl` > 0),
    a rollout of the run's own stating nothing always, as before; an average no rollout reads stays where the
    run keeps it (row 17180: every rollout copied and charged it)."""
    from dew.training.rollout import on_devices, referenced

    model = decoder()
    # A loss-side KL (`beta`) keeps the average whether or not the reward reads it.
    objective = GRPOObjective(model, seq_len=7, beta=0.1, reward_kl=reward_kl)
    if declared:
        params = nn.unbox(objective.init(jax.random.key(0)))
        rollout = RolloutScheduler.episodes(
            TextGeneration(model, params), answered, lambda episode: 1.0, objective=objective,
            max_prompt_tokens=4, max_new_tokens=4, max_turns=1, groups=2,
            sampling=Sampling(temperature=1.2, eos_token_ids=(3, 7), pad_token_id=12))
    else:
        def rollout(state, batch, key, **options):
            return batch
    state = Trainer(objective, optax.sgd(.01), key=jax.random.key(1)).initial_state()
    device, apart = jax.devices()[:2]
    state = jax.device_put(state, jax.sharding.make_single_device_sharding(apart))
    assert state.ema is not None
    mesh = jax.sharding.Mesh(np.array([device]), ("data",))
    policy, _, held = on_devices(state, jax.random.key(0), mesh, reference=referenced(rollout, objective))
    variables, ema = (sum(leaf.nbytes for leaf in jax.tree.leaves(tree)) for tree in (state.variables,
                                                                                    state.ema))
    copied = reward_kl > 0 or not declared
    assert held[device][0] == variables + (ema if copied else 0), (held, variables, ema)
    assert jax.tree.leaves(policy.variables)[0].sharding.device_set == {device}
    assert jax.tree.leaves(policy.ema)[0].sharding.device_set == ({device} if copied else {apart})


@pytest.mark.parametrize("built", ["episodes", "constructed"])
def test_an_episodes_rollout_owes_its_objective_what_a_sampled_one_does(built):
    """A native episodes rollout (`RolloutScheduler.episodes`) trains a GRPO objective as a sampled one
    does (one policy, `_rescores`, `reads_reference`): reading its ratio at `sampling_temperature` 0.7, its
    packed proximal column is rescored under the step's weights, the policy its loss scores (a ratio of 1
    over unchanged weights); and paying a reward-side reference penalty (`reward_kl`) over weights moved off
    the frozen reference, its group's advantages part where the same draws earn none unpenalized, where the
    episodes factory left both off (the 2026-11-26 audit: a ratio of 0.830 before any update, a penalty
    silently unpaid). Every episode earns one reward, so the group ties unpenalized and only the penalty, each
    sample's own summed log-ratio, can part it: a group's normalized advantages are the same for any
    penalty too small to reorder its rewards, which held the penalty's witness to a last bit once. A
    scheduler constructed over the factory's collection pays it too, as the step's objective states it
    (row 17294: one constructed apart left it unpaid, its reference copied for nothing)."""
    from model_support import moved

    from dew.objectives.rl.scheduler import scored_rows
    from dew.objectives.rl.sessions import ADVANTAGES_KEY, OLD_LOG_PROBS_KEY

    model = decoder()
    sampling = Sampling(temperature=1.2, eos_token_ids=(3, 7), pad_token_id=12)

    def rolled(reward_kl: float):
        objective = GRPOObjective(model, seq_len=7, sampling_temperature=0.7, reward_kl=reward_kl)
        params = nn.unbox(objective.init(jax.random.key(0)))
        state = Trainer(objective, optax.sgd(.01), key=jax.random.key(1)).initial_state()
        # The policy moved off the frozen reference it starts at, so the penalty it pays is not zero.
        state = dataclasses.replace(state, variables={
            **state.variables, "params": moved(state.variables["params"], jax.random.key(2), 0.3)})
        episodes = RolloutScheduler.episodes(
            TextGeneration(model, params), answered, lambda episode: 1.0, objective=objective,
            max_prompt_tokens=4, max_new_tokens=4, max_turns=1, groups=2, sampling=sampling)
        if built == "constructed":
            episodes = RolloutScheduler(episodes.acquisition, groups=2, scorer=objective)
        batch = {"task_id": np.array([31], np.int32)}
        packed = episodes(state, batch, jax.random.key(3), objective=objective)
        return objective, state, packed

    objective, state, penalized = rolled(0.5)
    np.testing.assert_array_equal(
        np.asarray(penalized[OLD_LOG_PROBS_KEY]),
        np.asarray(scored_rows(objective, state.variables, penalized, Progress(state.updates))))
    _, _, unpenalized = rolled(0.0)
    assert not np.any(np.asarray(unpenalized[ADVANTAGES_KEY]))
    assert np.any(np.asarray(penalized[ADVANTAGES_KEY]))
