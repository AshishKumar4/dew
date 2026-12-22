"""Masked discrete diffusion: the algebra in dew.diffusion.discrete and the
objective that trains a full-attention CausalTransformer with it on the LM
data path, through the general trainer.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from model_support import compiled_init

from dew.data.dataset import Loader
from dew.diffusion.discrete import MDLM, DiscreteProcess, LogLinear
from dew.nn.backbones import CausalTransformer
from dew.objectives.base import Step
from dew.objectives.diffusion import MaskedDiffusionObjective
from dew.training import Trainer

VOCAB = 7
MASK = VOCAB - 1


############################################################################################################
# Full attention on the CausalTransformer
############################################################################################################

def transformer(causal):
    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2,
                                    max_seq_len=8, causal=causal)


############################################################################################################
# Masked generation runs on what a model reads, not on its class
############################################################################################################


def test_a_masked_walk_whose_model_scores_nothing_refuses_rather_than_reveal_a_token(rng):
    """A model whose scores are NaN holds no distribution to reveal a token from, so masked generation
    raises instead of committing an arbitrary one; the same model with finite scores generates."""
    model = transformer(causal=False)
    variables = compiled_init(model, rng, jnp.zeros((1, 4), jnp.int32))
    process = DiscreteProcess(LogLinear(), mask_id=MASK)
    process.generate(model, variables, [[1, 2]], 3, key=0, steps=4)
    poisoned = jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan), variables)
    with pytest.raises(ValueError):
        process.generate(model, poisoned, [[1, 2]], 3, key=0, steps=4)


def test_masked_generation_reads_its_ids_as_every_parser_of_ids_does(rng):
    """NumPy integers are token ids as Python's are (`dew.batch.token_id`), so a request built
    from a tokenizer's arrays generates as one built from Python ints; a flag or a fraction where
    an id goes is refused."""
    model = transformer(causal=False)
    variables = compiled_init(model, rng, jnp.zeros((1, 4), jnp.int32))
    process = DiscreteProcess(LogLinear(), mask_id=MASK)
    python = process.generate(model, variables, [[1, 2]], 3, key=0, pad_token_id=0, eos_token_ids=(3,))
    arrays = process.generate(model, variables, [[1, 2]], 3, key=0, pad_token_id=np.int64(0),
                              eos_token_ids=(np.int32(3),))
    np.testing.assert_array_equal(arrays.tokens, python.tokens)
    for wrong in ({"pad_token_id": True}, {"eos_token_ids": (3.0,)}):
        with pytest.raises(ValueError):
            process.generate(model, variables, [[1, 2]], 3, key=0, **wrong)


def test_a_prompt_laid_out_by_its_coordinates_generates_as_its_fields_do(rng):
    """A request's `Coordinates` continue into its masked response as every other
    extension continues them (`ModelInputs.extended`): a left-padded prompt at
    given positions generates, token for token, what the same prompt as a
    validity and a positions field does, its response's positions read from and
    written to its `Coordinates` (audit AT-04)."""
    from dew.batch import COORDINATES_FIELD
    from dew.layout import coordinates
    from dew.nn.inputs import ModelInputs

    model = transformer(causal=False)
    tokens = jnp.array([[0, 1, 3], [2, 4, 5]])
    valid = jnp.array([[False, True, True], [True, True, True]])
    positions = jnp.array([[0, 2, 3], [0, 1, 2]])
    fields = ModelInputs(tokens, {"attention_mask": valid, "positions": positions})
    laid = ModelInputs(tokens, {COORDINATES_FIELD: coordinates((2, 3), valid=valid, positions=positions)})
    variables = compiled_init(model, rng, tokens)
    process = DiscreteProcess(LogLinear(), mask_id=MASK)
    expected = process.generate(model, variables, fields, 3, key=0, steps=4)
    generated = process.generate(model, variables, laid, 3, key=0, steps=4)
    np.testing.assert_array_equal(generated.tokens, expected.tokens)
    np.testing.assert_array_equal(generated.lengths, expected.lengths)


def test_a_bidirectional_media_wrapper_fills_a_response_after_an_image():
    """A multimodal wrapper around a bidirectional decoder answers the same
    capabilities its decoder does, so it fills a masked response after an
    image prompt: the prompt stays, and the response holds real tokens."""
    from dew.inference import MaskedGeneration
    from dew.nn.inputs import ModelInputs
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision

    text = CausalTransformer(vocab_size=32, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                             mlp_features=32, max_seq_len=16, causal=False, mask_token_id=31)
    model = MultimodalTransformer(
        text, SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2,
                           image_size=8, patch_size=4),
        GemmaProjector(text_width=16, patches_per_side=2, tokens_per_side=1),
        family="gemma3", image_token_id=1)
    tokens = jnp.array([[2, 1, 3, 4]])
    inputs = ModelInputs(tokens, {"image_indices": jnp.where(tokens == 1, 0, -1)},
                         {"pixel_values": jnp.linspace(-0.5, 0.5, 3 * 8 * 8).reshape(1, 1, 3, 8, 8)})
    task = MaskedGeneration(model, compiled_init(model, jax.random.key(0), tokens, **inputs.kwargs()),
                            DiscreteProcess(LogLinear(), mask_id=31), steps=4)
    generated = task(inputs, 5, key=0).host()
    np.testing.assert_array_equal(generated.tokens[:, :4], tokens)
    assert generated.tokens.shape == (1, 9) and not np.any(generated.tokens == 31)
    np.testing.assert_array_equal(generated.lengths, [5])


############################################################################################################
# A masked diffusion LM trains on the LM data path with no trainer change
############################################################################################################

SENTENCES = ["the cat sat on the mat.", "a dog ran in the park.", "rain fell on the roof.",
             "she read a long book.", "birds sing at dawn.", "we ate bread and jam.",
             "the sun set over hills.", "he wrote a short note."]
ROW = 24
BYTE_MASK = 256
ROWS = np.array([[ord(char) for char in text.ljust(ROW)] for text in SENTENCES], np.int32)


def corpus_batches():
    rng = np.random.RandomState(0)
    while True:
        yield {"text": ROWS[rng.randint(0, len(ROWS), 16)]}


def test_masked_diffusion_lm_memorises_the_toy_corpus():
    """1000 steps on eight sentences: the model fills half-masked rows of the
    corpus at over 80% accuracy where a random byte would be right 1 in 257
    times, and rows unmasked from nothing match a corpus sentence at a rate
    above the 0.19 that rows of random corpus characters reach (measured,
    tests/test_discrete.py at ac8809c). The loss reports the masked accuracy
    and the masked fraction beside the NELBO."""
    process = MDLM(mask_id=BYTE_MASK)()
    model = CausalTransformer(vocab_size=257, emb_features=64, num_layers=2, num_heads=4,
                                     max_seq_len=ROW, causal=False)
    objective = MaskedDiffusionObjective(model, process, ROW, steps=48, samples=16)

    trainer = Trainer(objective, optax.adam(3e-3), key=jax.random.PRNGKey(0))
    state = trainer.fit(Loader(train=lambda partition: corpus_batches(), val=None, records=None, batch=16),
                        steps=1000, log_every=500)
    params = state.variables

    loss, aux = objective.scalar_loss(
        params, {"text": ROWS}, Step(state.microstep, jax.random.PRNGKey(1), None)
    )
    assert jnp.isfinite(loss)
    assert set(aux.metrics) == {"masked_accuracy", "masked_fraction"}

    t = jnp.full((len(ROWS),), 0.5)
    masked, is_masked = process.corrupt(jax.random.PRNGKey(5), jnp.asarray(ROWS), t)
    filled, _ = process.denoiser(model, params)(masked, t)
    accuracy = float(jnp.sum((filled == ROWS) & is_masked) / jnp.sum(is_masked))
    assert accuracy > 0.8, accuracy

    artifact = objective.preview(params, {"text": ROWS}, Step(state.step, jax.random.PRNGKey(3), None))
    generated = np.asarray(artifact.tokens)
    assert generated.shape == (16, ROW) and not np.any(generated == BYTE_MASK)
    match = (generated[:, None, :] == ROWS[None, :, :]).mean(-1).max(-1)
    assert float(match.mean()) > 0.3, match
