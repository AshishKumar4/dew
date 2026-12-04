"""Request identities, bound policy snapshots and filtered draw likelihoods.

Bindings, shape buckets and cache pause/gather are Dew policies; Transformers oracles their tokens.
"""

import functools
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from model_support import decoder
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
    scores = torch.FloatTensor(np.asarray(logits).copy())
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


@pytest.mark.parametrize("sampling", [
    Sampling(temperature=0.7, top_p=0.6),
    Sampling(temperature=1.3, min_p=0.4),
    Sampling(temperature=0.8, top_k=9, top_p=0.8, min_p=0.35),
    None,
])
def test_cached_generation_records_the_transformers_filtered_distribution(task, sampling):
    """Transformers 5.16.1 filters in temperature/top-k/top-p/min-p order.
    The selected action's raw and filtered log probabilities agree to 3e-6.
    None is a source whose generation config names controls beyond the
    common ones (`SOURCE_CHAIN`): it draws from its own chain
    (`PretrainedDecoder.text_generation`) as transformers' chain built from
    that config filters (`source_warped`), every draw in its support
    (row 4410).
    """
    from pathlib import Path

    from dew.interop.pretrained import PretrainedDecoder

    inputs = jnp.array([[1, 2], [4, 5]])
    if sampling is None:
        source = PretrainedDecoder(task.model, task.variables, None, {}, Path("."), {},
                                   generation_config=SOURCE_CHAIN)
        generation = source.text_generation()
    else:
        generation = functools.partial(task, sampling=sampling)
    actual = generation(inputs, 4, key=jax.random.key(1))
    for step in range(4):
        prefix = actual.tokens[:, :2 + step]
        logits = task.model.apply(task.variables, prefix)[:, -1]
        filtered = source_warped(prefix, logits) if sampling is None else warped(logits, sampling)
        selected = np.asarray(actual.tokens[:, 2 + step])
        expected = filtered[np.arange(2), selected]
        assert np.all(np.isfinite(expected))
        np.testing.assert_allclose(actual.behavior_log_probs[:, step], expected, atol=3e-6, rtol=0)
        raw = torch.tensor(np.asarray(logits).copy()).log_softmax(-1).numpy()[np.arange(2), selected]
        np.testing.assert_allclose(actual.raw_log_probs[:, step], raw, atol=3e-6, rtol=0)
    repeated = generation(inputs, 4, key=jax.random.key(1))
    np.testing.assert_array_equal(repeated.tokens, actual.tokens)


def test_a_source_binds_a_chain_only_for_controls_its_policy_lacks(task):
    """A source's common controls are its `Sampling` value. A control the
    policy does not carry (epsilon sampling) binds the complete chain,
    built in the reference's order with the policy's own transforms in it.
    An explicit policy replaces both, while the row count stays the source's."""
    from pathlib import Path

    from dew.interop.pretrained import PretrainedDecoder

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
