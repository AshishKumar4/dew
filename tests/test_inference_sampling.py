"""Request identities, bound policy snapshots and filtered draw likelihoods.

Bindings, shape buckets and cache pause/gather are Dew policies; Transformers oracles their tokens.
"""

import functools
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from arm_arithmetic import summed_as_run
from model_support import decoder, float64_twin
from reference_error import as_given, assert_as_exact, widened
from transformers.generation.logits_process import (
    EpsilonLogitsWarper,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
    TypicalLogitsWarper,
)

from dew.inference import TextGeneration, tasks
from dew.interop.pretrained import PretrainedDecoder
from dew.nn.inputs import ModelInputs
from dew.sampling import Sampling
from dew.sampling.text import generate
from dew.telemetry.compiles import Compiles


@pytest.fixture
def task():
    model = decoder()
    variables = model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    return TextGeneration(model, variables)


@pytest.fixture
def roomy():
    """The same decoder with a context wide enough to hold a shape bucket."""
    model = decoder().clone(max_seq_len=1024)
    variables = model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    return TextGeneration(model, variables, sampling=Sampling(temperature=0))


def ramp(width):
    """A prompt of `width` in-vocabulary ids."""
    return np.tile(np.arange(1, 13, dtype=np.int32), width)[None, :width]


def warped(logits, sampling):
    """`sampling`'s filtered log probabilities of `logits` as transformers 5.16.1's warpers filter them, in
    temperature/top-k/top-p/min-p order, in the logits' own dtype."""
    scores = torch.from_numpy(np.asarray(logits).copy())
    inputs = torch.LongTensor(np.zeros((scores.shape[0], 1), dtype=np.int64))
    scores = TemperatureLogitsWarper(sampling.temperature)(inputs, scores)
    if sampling.top_k is not None:
        scores = TopKLogitsWarper(sampling.top_k)(inputs, scores)
    if sampling.top_p < 1:
        scores = TopPLogitsWarper(sampling.top_p)(inputs, scores)
    if sampling.min_p > 0:
        scores = MinPLogitsWarper(sampling.min_p)(inputs, scores)
    return scores.log_softmax(-1).numpy()


SOURCE_CHAIN = {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "min_p": 0.05, "repetition_penalty": 1.3,
                "typical_p": 0.9, "epsilon_cutoff": 0.01}
"""A source's generation config of every control transformers' chain applies beside the common ones."""


def source_warped(prefix, logits) -> np.ndarray:
    """`SOURCE_CHAIN`'s filtered log probabilities as transformers 5.16.1 builds the chain from a generation
    config: the repetition penalty over the prefix, then temperature, its default top-k of 50, top-p,
    min-p, typical and epsilon sampling, in that order."""
    ids = torch.LongTensor(np.asarray(prefix, np.int64))
    scores = torch.tensor(np.asarray(logits).copy())
    scores = RepetitionPenaltyLogitsProcessor(SOURCE_CHAIN["repetition_penalty"])(ids, scores)
    for warper in (TemperatureLogitsWarper(SOURCE_CHAIN["temperature"]), TopKLogitsWarper(50),
                   TopPLogitsWarper(SOURCE_CHAIN["top_p"]), MinPLogitsWarper(SOURCE_CHAIN["min_p"]),
                   TypicalLogitsWarper(SOURCE_CHAIN["typical_p"]),
                   EpsilonLogitsWarper(SOURCE_CHAIN["epsilon_cutoff"])):
        scores = warper(ids, scores)
    return scores.log_softmax(-1).numpy()


POLICIES = {"top-p": Sampling(temperature=0.7, top_p=0.6), "min-p": Sampling(temperature=1.3, min_p=0.4),
            "chained": Sampling(temperature=0.8, top_k=9, top_p=0.8, min_p=0.35), "source": None}
"""The policies a cached generation draws by: three of `Sampling`'s, and a source's own chain
(`SOURCE_CHAIN`, None)."""
POLICY_SEEDS = {"top-p": 16, "min-p": 32, "chained": 64, "source": 16}
"""Each policy's declared draws of prompts and keys for check 1 of the likelihoods its generation records,
sized by `seeds_for` paired with the recorded arm on an AMD host."""
STEPS = 4
"""The tokens each draw generates after its prompt of two."""


def recorded(generation, vocab: int):
    """`generation`'s draw and its arm (check 1): eight prompts of two ids drawn below `vocab` and a key,
    beside the tokens `generation` draws from them over `STEPS` steps, drawn in the arithmetic the arm replays
    them in (`summed_as_run`); the arm, the raw and filtered likelihoods the generation records of those
    tokens, drawn again bit for bit."""
    def draw(seed):
        prompt = np.random.default_rng([4410, seed]).integers(1, vocab, (8, 2)).astype(np.int32)
        key = np.asarray(jax.random.key_data(jax.random.key(seed)))
        with summed_as_run():
            tokens = np.asarray(generation(prompt, STEPS, key=jax.random.wrap_key_data(key)).tokens)
        return prompt, key, tokens

    @as_given
    def run(prompt, key, tokens):
        result = generation(prompt, STEPS, key=jax.random.wrap_key_data(key))
        np.testing.assert_array_equal(result.tokens, tokens)
        return {"behavior": result.behavior_log_probs, "raw": result.raw_log_probs}
    return draw, run


def scored(model, variables, filtered, *, wide: bool = False):
    """Each drawn token's raw and filtered log probability (`filtered(prefix, logits)`, transformers' chain),
    from a full forward over its prompt and the tokens drawn before it, a forward a step at the width that
    step reads: in fp32, or `wide` the decoder's float64 twin over its variables widened, the filtering in
    float64 too, the truth."""
    if wide:
        with jax.enable_x64(new_val=True):
            model, variables = float64_twin(model), widened(variables)
    forward = jax.jit(model.apply)

    @as_given
    def run(prompt, _key, tokens):
        rows, found = np.arange(len(tokens)), {"behavior": [], "raw": []}
        for step in range(STEPS):
            prefix, selected = tokens[:, :prompt.shape[1] + step], tokens[:, prompt.shape[1] + step]
            with jax.enable_x64(new_val=wide):
                logits = np.asarray(forward(variables, jnp.asarray(prefix))[:, -1])
            found["behavior"].append(filtered(prefix, logits)[rows, selected])
            found["raw"].append(torch.from_numpy(logits).log_softmax(-1).numpy()[rows, selected])
        return {name: np.stack(values, axis=1) for name, values in found.items()}
    return run


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_cached_generation_records_the_transformers_filtered_distribution(task, policy):
    """A cached generation records each drawn token's raw and filtered log probability on par with
    transformers' chain over full forwards (check 1, from the decoder's float64 twin filtered in float64),
    over drawn prompts and keys: transformers 5.16.1 filters in temperature/top-k/top-p/min-p order. The
    source is one whose generation config names controls beyond the common ones (`SOURCE_CHAIN`): it draws
    from its own chain (`PretrainedDecoder.text_generation`) as transformers' chain built from that config
    filters (`source_warped`), every draw in its support (row 4410)."""
    sampling = POLICIES[policy]
    generation = (functools.partial(task, sampling=sampling) if sampling is not None else
                  PretrainedDecoder(task.model, task.variables, None, {}, Path("."), {},
                                    generation_config=SOURCE_CHAIN).text_generation())

    def filtered(prefix, logits):
        return source_warped(prefix, logits) if sampling is None else warped(logits, sampling)

    draw, ours = recorded(generation, task.model.vocab_size)
    assert_as_exact(ours, scored(task.model, task.variables, filtered), draw,
                    f"a cached generation's {policy} likelihoods", seeds=POLICY_SEEDS[policy],
                    truth_fn=scored(task.model, task.variables, filtered, wide=True))


def test_a_source_binds_a_chain_only_for_controls_its_policy_lacks(task):
    """A source's common controls are its `Sampling` value. A control the
    policy does not carry (epsilon sampling) binds the complete chain,
    built in the reference's order with the policy's own transforms in it.
    An explicit policy replaces both, while the row count stays the source's."""
    source = PretrainedDecoder(task.model, task.variables, None, {}, Path("."), {},
                               generation_config={"do_sample": True, "temperature": 0.7, "top_p": 0.4,
                                                  "min_p": 0.1, "num_return_sequences": 2})
    altered = replace(source, generation_config={**source.generation_config,
                                                 "repetition_penalty": 2.0, "typical_p": 0.9})
    bound = altered.text_generation()
    assert bound.sampling.logits is None and bound.n == 2
    assert (bound.sampling.repetition_penalty, bound.sampling.typical_p) == (2.0, 0.9)
    rare = replace(altered, generation_config={**altered.generation_config, "epsilon_cutoff": 0.01})
    # It binds a chain of its own, whose draws are transformers' chain's (`source_warped`).
    assert rare.text_generation().sampling.logits is not None
    override = rare.text_generation(sampling=Sampling(temperature=0))
    assert override.sampling.logits is None and override.n == 2
    assert override.sampling.repetition_penalty == 1.0
    plain = override([[1, 2]], 6, key=jax.random.key(1), n=1)
    np.testing.assert_array_equal(plain.behavior_log_probs, 0)
    penalized = override([[1, 2]], 6, key=jax.random.key(1), n=1,
                         sampling=Sampling(temperature=0, repetition_penalty=2.0))
    assert not np.array_equal(np.asarray(plain.tokens), np.asarray(penalized.tokens))


def test_a_budget_inside_a_bucket_returns_the_budget_and_what_the_budget_draws(roomy):
    """A 100-token budget scans the 128-trip bucket and hands back 100 tokens
    per row: the same tokens, lengths and termination the 100-trip scan over
    the same cache draws, and one executable for both budgets. Their
    likelihoods are two programs' of one arithmetic, which check 1 holds to a
    full forward's (test_text_rollout_contract's padded and cached sites), not
    bit for bit here."""
    prompt, budget = ramp(40), 100
    shaped, trips, capacity = tasks._bucketed(ModelInputs.from_value(prompt), budget,
                                              roomy.model.max_seq_len)
    assert (shaped.tokens.shape[1], trips, capacity) == (64, 128, 256)
    exact = generate(tasks.cache_sized(roomy.model, capacity), roomy.variables, shaped, budget,
                     key=3, sampling=roomy.sampling)
    drawn = roomy(prompt, budget, key=3)
    assert drawn.tokens.shape == (1, 40 + budget) and drawn.behavior_log_probs.shape == (1, budget)
    np.testing.assert_array_equal(drawn.tokens[:, -budget:], exact.tokens[:, -budget:])
    np.testing.assert_array_equal(drawn.lengths, exact.lengths)
    np.testing.assert_array_equal(drawn.terminated, exact.terminated)
    # The bucket's whole budget runs the executable the smaller one compiled.
    with Compiles("_checked") as again:
        roomy(prompt, 128, key=3)
    assert again.count == 0


def test_a_decoder_stating_a_longer_context_draws_past_the_cache_it_opens_by_default(roomy):
    """A decoder whose default cache (`max_seq_len`, 64 slots) a loader opens below the context its checkpoint
    states (`context_length`, 1024): a request past that cache and within the context draws on a cache sized
    to it (`tasks.cache_ceiling`, the stated context), the tokens a decoder opened at the whole context draws,
    its shape bucket's (40 + 100 slots, a 256-slot cache) or, where that bucket passes the context, its own
    (40 + 600 slots: a 2048-slot bucket, a 640-slot cache), or the context's where a padded row's slots pass
    it (40 real tokens padded to 1024 slots and 100 more: a 1024-slot cache, which its real tokens fit); one
    past the context is refused, as before."""
    capped = TextGeneration(roomy.model.clone(max_seq_len=64, context_length=1024), roomy.variables,
                            sampling=roomy.sampling)
    prompt = ramp(40)
    for budget in (100, 600):
        np.testing.assert_array_equal(capped(prompt, budget, key=3).tokens,
                                      roomy(prompt, budget, key=3).tokens)
    padded = tasks._padded(ModelInputs.from_value(prompt), 1024)
    np.testing.assert_array_equal(capped(padded, 100, key=3).tokens[:, -100:],
                                  roomy(prompt, 100, key=3).tokens[:, -100:])
    with pytest.raises(ValueError):
        capped(prompt, 1000, key=3)


def test_a_policy_names_only_the_controls_that_shape_its_draws_to_a_remote_engine():
    """A remote engine refuses a policy by the controls it would leave out (`Sampling.active`): a plain
    `Sample`, what a policy naming no strategy runs, and a sampling filter at zero temperature, whose chain
    runs none, shape no draw and are not named (row 16562: each refused a request it could serve); the
    filter at a temperature that samples still is."""
    from dew.sampling.strategies import Sample

    names = ("typical_p", "top_k", "strategy", "temperature")
    greedy = Sampling(strategy=Sample(), temperature=0.0, typical_p=0.5, top_k=4)
    assert greedy.active(names) == ["temperature"]
    assert Sampling(temperature=0.7, typical_p=0.5).active(names) == ["typical_p", "temperature"]


@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["greedy", "sampled"])
@pytest.mark.parametrize("undefined", [np.nan, np.inf, -np.inf], ids=["nan", "infinity", "nothing finite"])
def test_an_active_row_without_a_distribution_is_refused_and_an_idle_one_changes_no_draw(
        undefined, temperature):
    """A row whose logits hold a NaN or a `+inf`, or none finite, has no distribution: active, it raises,
    drawn greedily or sampled; idle, it leaves the row beside it the token and likelihood it draws beside a
    sound one."""
    from jax.experimental import checkify

    from dew.sampling import decoding
    from dew.sampling.strategies import draw

    sound = np.array([0.5, 3.0, -np.inf, 1.0], np.float32)
    broken = np.where(np.arange(4) == 0, undefined, -np.inf if undefined < 0 else sound).astype(np.float32)
    transform = decoding.chain(Sampling(temperature=temperature).components()[0])

    def drawn(beside, *, active: bool) -> list[np.ndarray]:
        """The first row's token and likelihood, drawn beside another, `active` or idle."""
        state = decoding.StepState(
            jnp.zeros((2, 4), jnp.int32), jnp.ones((2, 4), bool), jnp.ones(2, jnp.int32),
            jnp.array([True, active]), jax.random.split(jax.random.key(0), 2))
        failed, (token, _, likelihood, _) = checkify.checkify(
            lambda logits: draw(state, logits, transform))(jnp.stack([sound, beside]))
        failed.throw()
        return [np.asarray(token)[0], np.asarray(likelihood)[0]]

    with pytest.raises(checkify.JaxRuntimeError):
        drawn(broken, active=True)
    np.testing.assert_array_equal(drawn(broken, active=False), drawn(sound, active=True))
