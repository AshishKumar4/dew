"""Text generation: the cached decode loop has to agree with the plain model.

Greedy generation is the strict check, because it must reproduce, token for
token, what walking the argmax of a full forward pass produces. The copy task is
the end-to-end one: train a tiny decoder with plain optax, then read the
sequence back out of generate().
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER, compiled_init

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.sampling import Sampling, generate

VOCAB = 29


def tiny(**overrides):
    config = {"vocab_size": VOCAB, **TINY_DECODER}
    return CausalTransformer(**{**config, **overrides})


def test_every_native_sampler_takes_the_key_it_draws_from(rng):
    """A native draw needs its key: each sampler run without one is refused at the call (a TypeError,
    the key a required keyword rather than a None that the request refuses, `request_key`), and run with
    one draws: a decoder's generation, a block denoiser's and a masked one's, and a text-to-image task's
    preparation and its whole walk."""
    from flax import linen as nn
    from test_discrete import MASK, transformer
    from test_inference_tasks import Counting

    from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
    from dew.diffusion.block import BlockProcess
    from dew.diffusion.discrete import DiscreteProcess, LogLinear
    from dew.inference import TextToImage
    from dew.inputs import Field, InputSpec
    from dew.sampling import Euler

    class Scaled(nn.Module):
        @nn.compact
        def __call__(self, x, time, train=False):
            return x * self.param("scale", nn.initializers.ones, ())

    decoder = tiny()
    prompt = jax.random.randint(rng, (2, 4), 0, VOCAB)
    decoder_params = compiled_init(decoder, rng, prompt)
    counting = Counting()
    masked = transformer(causal=False)
    image = TextToImage(Scaled(), Process(FlowMatchingScheduler(), DirectPredictionTransform()),
                        InputSpec(Field("image", (2, 2, 1))), {"params": {"scale": jnp.ones(())}}, steps=1,
                        guidance=None, solver=Euler())
    samplers = {
        "generate": functools.partial(generate, decoder, decoder_params, prompt, 2),
        "block": functools.partial(BlockProcess(canvas_length=4, vocab_size=11).generate, counting,
                                   counting.init(rng, jnp.zeros((1, 4), jnp.int32)), [[1, 5, 7]], 4),
        "masked": functools.partial(DiscreteProcess(LogLinear(), mask_id=MASK).generate, masked,
                                    masked.init(rng, jnp.zeros((1, 4), jnp.int32)), [[1, 2]], 3, steps=4),
        "prepare": functools.partial(image.prepare, ""),
        "image": functools.partial(image, ""),
    }
    for name, sampler in samplers.items():
        with pytest.raises(TypeError):
            sampler()
        assert sampler(key=0) is not None, name


DRAWN_SEEDS = 16
"""The drawn tokens' log probabilities' declared draws of prompts against a full forward (check 1), sized
by `seeds_for` paired with the decode on the CPU."""


def test_drawn_tokens_continue_the_prompts_positions_as_its_response_does(rng):
    """The cache continues a prompt's logical positions by the rule its
    response does (`ModelInputs.extended`): from its last real token's, which
    a document reset lowered below an earlier one in the first two rows, and
    past a left-padded row's offset ones and a plain row's. The greedy decode
    is then the walk of a full forward over the request extended token by
    token, and each drawn token's log probability is on par with the walk's
    forward that chose it, at the width its step reads (ledger 1543), from
    the float64 forward over the walk over drawn prompts (check 1)."""
    from reference_error import as_given, assert_as_exact, widened

    from dew.nn.inputs import ModelInputs

    model = tiny()
    metadata = {
        "positions": jnp.asarray([[0, 1, 2, 0, 1], [5, 6, 7, 8, 0], [0, 3, 4, 5, 6], [0, 1, 2, 3, 4]],
                                 jnp.int32),
        "attention_mask": jnp.asarray([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
                                      bool)}
    params = compiled_init(model, rng, jnp.zeros((4, 5), jnp.int32))
    wide = tiny(dtype=jnp.float64)

    def compiled(model):
        """`model`'s full forward compiled, as a user runs it, a program each request length."""
        return jax.jit(lambda params, tokens, fields: model.apply(params, tokens, **fields))

    forward, wide_forward = compiled(model), compiled(wide)

    def draw(seed):
        return (np.asarray(jax.random.randint(jax.random.key(seed), (4, 5), 0, VOCAB)),)

    def walked_logits(tokens):
        """The request extended token by token by a full forward's greedy choice, and each step's
        logits, from its forward over the request so far."""
        walked, steps = ModelInputs(jnp.asarray(tokens), metadata), []
        for _ in range(8):
            logits = forward(params, walked.tokens, walked.kwargs())[:, -1]
            steps.append(logits)
            walked = walked.extended(jnp.argmax(logits, axis=-1)[:, None].astype(jnp.int32))
        return walked, jnp.stack(steps, axis=1)

    def walk(tokens):
        return walked_logits(tokens)[0]

    @as_given
    def scored(tokens):
        """Each drawn token's log probability under the walk's forward that chose it."""
        walked, logits = walked_logits(np.asarray(tokens))
        log_probs = jax.nn.log_softmax(logits)
        return np.asarray(jnp.take_along_axis(log_probs, walked.tokens[:, 5:, None], axis=-1)[..., 0])

    @as_given
    def drawn(tokens):
        generated = generate(model, params, ModelInputs(jnp.asarray(tokens), metadata), 8,
                             key=jax.random.PRNGKey(0), sampling=Sampling(temperature=0))
        np.testing.assert_array_equal(generated.tokens, walk(np.asarray(tokens)).tokens)
        return np.asarray(generated.raw_log_probs)

    def truth(tokens):
        # The float32 walk's tokens, then the float64 forward's log probabilities of them.
        with jax.enable_x64(new_val=False):
            walked = walk(np.asarray(tokens))
        log_probs = jax.nn.log_softmax(wide_forward(widened(params), walked.tokens, walked.kwargs())[:, 4:-1])
        return np.asarray(jnp.take_along_axis(log_probs, walked.tokens[:, 5:, None], axis=-1)[..., 0])

    assert_as_exact(drawn, scored, draw, "drawn log probabilities", seeds=DRAWN_SEEDS,
                    truth_fn=as_given(truth))
