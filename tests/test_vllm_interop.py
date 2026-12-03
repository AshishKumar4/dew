"""A decoder Dew trained and exported, served by a live vLLM server.

Network-marked, so an ordinary `-m "not network"` run deselects it, and it
skips rather than fails without a server. Nothing downloads: the served
model is a tiny Llama-layout export from a real Dew run, and the reference
side reads those same files back through `Pretrained.load`.

What is held to account is `OpenAICompletion(provider="vllm")` against a
real vLLM engine: asked for the model's own argmax, the server reproduces
Dew's greedy draw token for token, and the vLLM-only controls the client
places in `extra_body` change what the server's sampler does. The launch:

    NVIDIA_TF32_OVERRIDE=0 vllm serve <export> --host 127.0.0.1 --port <port> \
        --dtype float32 --enforce-eager --gpu-memory-utilization 0.2 --max-num-seqs 8 \
        --trust-request-chat-template
    OPENAI_BASE_URL=http://127.0.0.1:<port>/v1 pytest tests/test_vllm_interop.py

The last flag is what lets a chat request carry the template the export
does not ship; a host whose gcc is newer than the CUDA toolkit allows also
needs VLLM_USE_FLASHINFER_SAMPLER=0, or the engine fails to build
FlashInfer's sampling kernels at startup.

`--dtype float32` is what the logprob check below holds the server to: its
logprobs as exact as Dew's own fp32 ones, the truth Dew's float64 forward.
On an Ampere or Hopper GPU the server's float32 matmuls run in TF32 unless
cuBLAS is told otherwise (`NVIDIA_TF32_OVERRIDE=0`): in TF32 its logprobs
sat 1.2e-3 from float64 against Dew's 3.7e-6, and the greedy draw parted at
its first token (ledger 2101).
The export records no `torch_dtype`, so vLLM's own default serves it in
bfloat16 through FlashAttention instead of fp32 through Triton: the argmax
survives that on these prompts, but the reported logprobs move from within
0.0013 of Dew's own to within 0.017, which the check refuses.
This checkpoint's margin between first and second choice reaches down to
0.07 in logits, so neither dtype flips a token here; a wider model or a
longer draw is where that stops being true.

The base URL comes from the SDK's own variable, and the model id vLLM
reports is the path it was started with, which is how the reference finds
the same weights. Without `OPENAI_BASE_URL` the SDK would address
api.openai.com, so an unset variable skips.
"""

import functools
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from float64_terms import float64_forward
from model_support import attending
from reference_error import as_given, assert_as_exact

from dew.inference import OpenAICompletion
from dew.interop import Pretrained
from dew.nn.inputs import ModelInputs
from dew.sampling.text import Sampling, generate

openai = pytest.importorskip("openai", reason="optional inference-clients extra")


pytestmark = pytest.mark.network

PROMPTS = ("The trainer", "Dew trains", "The model", "This recipe")
DRAWN = 8
LOGPROB_SEEDS = 8
"""Check 1's declared seeds for the served logprobs, drawn prompts of 4 to 8 ids."""
GREEDY = Sampling(temperature=0.0)
"""Argmax on both sides. vLLM overrides top-p/top-k/min-p at temperature
zero, so a control's effect is only observable at a live temperature."""


def greedy(loaded: Pretrained, head: list[int], count: int) -> list[int]:
    """Dew's fp32 argmax continuation of one prompt, as token ids."""
    drawn = generate(loaded.model, loaded.variables,
                     ModelInputs(tokens=jnp.asarray([head], jnp.int32)), count,
                     key=jax.random.key(0), sampling=GREEDY)
    return [int(token) for token in np.asarray(drawn.tokens)[0, len(head):]]


@pytest.fixture(scope="module")
def client() -> OpenAICompletion:
    """`OpenAICompletion` bound to whatever model the live server serves."""
    if not os.environ.get("OPENAI_BASE_URL"):
        pytest.skip("set OPENAI_BASE_URL to a live vLLM server's /v1 endpoint")
    sdk = openai.OpenAI(api_key="dew", max_retries=0)
    try:
        served = sdk.models.list().data
    except openai.APIConnectionError as unreachable:
        pytest.skip(f"no server at {os.environ['OPENAI_BASE_URL']}: {unreachable}")
    if not (Path(served[0].id) / "config.json").is_file():
        pytest.skip(f"served model {served[0].id!r} is not a local export directory")
    return OpenAICompletion(served[0].id, sdk, provider="vllm")


@pytest.fixture(scope="module")
@attending("xla")
def reference(client):
    """The served export read back into Dew: its tokenizer and fp32 model."""
    from transformers import AutoTokenizer

    return (AutoTokenizer.from_pretrained(client.model, local_files_only=True),
            Pretrained.load(client.model, dtype="float32"))


@pytest.fixture(scope="module")
def continuation(client) -> str:
    """The server's greedy answer to the first prompt, which the argmax test
    below ties to Dew's own draw; the control tests compare against it."""
    return client(PROMPTS[0], DRAWN, sampling=GREEDY).texts[0]


@attending("xla")
def test_choices_stay_in_prompt_order_under_one_aggregate_usage(client, reference):
    """Many prompts are one request, and its usage is one total.

    The completions API reports no per-choice usage, so the client fills a
    per-choice count only where the aggregate is unambiguous: a single
    choice. The batch's answers still have to arrive in prompt order, which
    is the client's own reordering of the server's `index` fields.
    """
    tokenizer, _ = reference
    batch = client(list(PROMPTS), DRAWN, sampling=GREEDY)
    apart = tuple(client(prompt, DRAWN, sampling=GREEDY).texts[0] for prompt in PROMPTS)
    single = client(PROMPTS[0], DRAWN, sampling=GREEDY)

    assert batch.texts == apart
    assert batch.finish_reasons == ("length",) * len(PROMPTS)
    assert batch.usage is not None and batch.usage.completion_tokens == DRAWN * len(PROMPTS)
    assert batch.usage.prompt_tokens == sum(
        len(tokenizer.encode(prompt, add_special_tokens=False)) for prompt in PROMPTS)
    assert batch.token_counts == (None,) * len(PROMPTS)
    assert single.token_counts == (single.usage.completion_tokens,) == (DRAWN,)


@attending("xla")
def test_the_server_reports_dews_own_logprobs(client, reference):
    """Tighter than the token identity, and it drifts first.

    A logprob is a number rather than a decision, so it moves before an
    argmax flips. Both engines score in fp32 here and the kernels differ:
    the server's logprobs are as exact as Dew's own fp32 ones over drawn
    prompts (check 1), the truth Dew's float64 forward of the same weights
    over the same tokens.
    """
    tokenizer, loaded = reference
    forward = jax.jit(loaded.model.apply)

    def draw(seed):
        rng = np.random.default_rng([0x7117, seed])
        return (rng.integers(0, tokenizer.vocab_size, int(rng.integers(4, 9))).astype(np.int32),)

    @functools.cache
    def answered(prompt: tuple) -> tuple[list[int], list[int], list[float]]:
        """The server's greedy answer to the drawn ids' text: the prompt's ids, its tokens, their logprobs."""
        text = tokenizer.decode(list(prompt))
        choice = client(text, DRAWN, sampling=GREEDY, logprobs=1,
                        extra_body={"return_token_ids": True}).responses[0].choices[0]
        assert len(choice.logprobs.token_logprobs) == DRAWN, text
        return (tokenizer.encode(text, add_special_tokens=False), list(choice.token_ids),
                [float(value) for value in choice.logprobs.token_logprobs])

    def scored(logits, head, tokens):
        logits = np.asarray(logits, np.float64)
        places = len(head) + np.arange(len(tokens)) - 1
        return logits[places, tokens] - np.logaddexp.reduce(logits[places], axis=-1)

    @as_given
    def served(ids):
        return np.asarray(answered(tuple(np.asarray(ids).tolist()))[2])

    @as_given
    def dews(ids):
        head, tokens, _ = answered(tuple(np.asarray(ids).tolist()))
        logits = forward(loaded.variables, jnp.asarray([head + tokens], jnp.int32))[0]
        places = len(head) + np.arange(len(tokens)) - 1
        return np.asarray(jax.nn.log_softmax(logits)[places, np.asarray(tokens)], np.float64)

    @as_given
    def wide(ids):
        head, tokens, _ = answered(tuple(np.asarray(ids).tolist()))
        ids = jnp.asarray([head + tokens], jnp.int32)
        return scored(np.asarray(float64_forward(loaded.model, loaded.variables, ids)[0])[0], head, tokens)

    assert_as_exact(served, dews, draw, "vLLM's reported logprobs", seeds=LOGPROB_SEEDS, truth_fn=wide)
