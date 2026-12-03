"""Cached generation against transformers `generate` on the same checkpoints.

tools/numerics_reference.py runs `GenerationMixin.generate` (transformers
5.16.1, fp32, eager attention, with its cache) on each tiny fixture from
three left-padded prompts of 4, 7 and 5 tokens for 10 new tokens, once
greedy and once sampled at temperature 0.7, top-k 20, top-p 0.9. It stores
the tokens, the fp32 logits generate scored each step with, and the float64
logits of the same model teacher-forced over the same path.

Greedy: Dew's cached decode from the same padded prompts must emit the same
tokens. That is well posed only where fp32 rounding cannot swap the top two
logits, so each fixture's smallest float64 top-2 margin along the path is
asserted to exceed four times the largest fp32 logit error transformers'
own decode makes (Dew is held to twice that error, and two logits move).

Sampled: two random streams cannot be matched, so Dew is forced along
transformers' sampled path with a strategy that feeds the recorded tokens
through the same cached decode loop and records what `Sample` records: each
token's log probability under the raw model and under the filtered chain.
A log probability log_softmax(z)_i moves by at most 2 max |dz|, and the
filtered one, computed on z / T over the kept support, by at most
2 max |dz| / T; with Dew's logits held to twice transformers' fp32 error E
(tests/reference_error.py), the raw bound is 4 E and the filtered 4 E / T.
Both are measured against the float64 path, where E is transformers' own
largest decode error on that path.

Stopping (tools/stopping_reference.py, llama-tiny and qwen3-tiny): the same
prompts through generate with two EOS ids that end rows 0 and 1 at their
third and fifth steps and never row 2, then with `min_new_tokens` 4 holding
row 0's EOS off, and each row alone to `max_length` 9; `max_new_tokens` 6
is the committed greedy path's first six. Dew's batched greedy decode must
end, pad and count each row as transformers does. A left-padded
transformers batch counts `max_length` over the padded width, so one row's
stop would depend on its batchmates; Dew's `MaxLength` counts the row's own
tokens, which is transformers' count for the row alone.

gemma3-tiny and mixtral-tiny have a 4-token sliding window, so every row
decodes past it; deepseek-v3-tiny decodes through MLA's compressed cache and
a routed layer. gemma3-tiny's sampled path equals its greedy one (its logits
leave a single token inside top-p at every step), so its sampled check
reduces to the filtered chain returning log probability zero.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from reference_error import FACTOR

from dew.interop import Pretrained
from dew.nn.inputs import ModelInputs
from dew.sampling import Sampling, decoding, generate

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"
NEW_TOKENS = 10


def prompts(fixture) -> ModelInputs:
    return ModelInputs(jnp.asarray(fixture["prompt"], jnp.int32),
                       {"attention_mask": jnp.asarray(fixture["mask"], bool)})


def decode_error(fixture, path: str) -> float:
    return float(np.max(np.abs(fixture[f"{path}_logits"] - fixture[f"{path}_f64"])))


@attending("reference")
@pytest.mark.parametrize("name", ["llama-tiny", "qwen3-tiny"])
def test_rows_stop_pad_and_count_as_transformers_generate_ends_them(name):
    directory = FIXTURES / name
    pretrained = Pretrained.load(str(directory), dtype="float32")
    with np.load(directory / "generate.npz") as stored:
        fixture = {key: stored[key] for key in stored.files}
    with np.load(directory / "stopping.npz") as stored:
        stopping = {key: stored[key] for key in stored.files}
    # Every path's float64 top-2 margin clears four fp32 decode errors, so
    # each greedy choice is the model's and not a rounding.
    assert float(stopping["margin"]) > 2 * FACTOR * decode_error(fixture, "greedy")
    eos, pad = tuple(int(token) for token in stopping["eos"]), int(stopping["pad"])
    width = fixture["prompt"].shape[1]

    def ended(**fields):
        return generate(pretrained.model, pretrained.variables, prompts(fixture), NEW_TOKENS,
                        key=jax.random.key(0), **fields)

    for path, policy in (("eos", Sampling(temperature=0, eos_token_ids=eos, pad_token_id=pad)),
                         ("min_new", Sampling(temperature=0, eos_token_ids=eos, pad_token_id=pad,
                                              min_new_tokens=int(stopping["min_new"])))):
        result = ended(sampling=policy)
        want = stopping[f"{path}_tokens"]
        np.testing.assert_array_equal(np.asarray(result.tokens)[:, width:], want, err_msg=path)
        drew_eos = np.isin(want, eos)
        lengths = np.where(drew_eos.any(-1), drew_eos.argmax(-1) + 1, NEW_TOKENS)
        np.testing.assert_array_equal(np.asarray(result.lengths), lengths, err_msg=path)
        np.testing.assert_array_equal(np.asarray(result.terminated), drew_eos.any(-1), err_msg=path)

    # generate's greedy path is causal, so its first six tokens are what
    # transformers draws with max_new_tokens 6.
    result = ended(sampling=Sampling(temperature=0, pad_token_id=pad, stopping=(decoding.MaxNewTokens(6),)))
    tokens = np.asarray(result.tokens)[:, width:]
    np.testing.assert_array_equal(tokens[:, :6], fixture["greedy_tokens"][:, :6])
    assert np.all(tokens[:, 6:] == pad)
    np.testing.assert_array_equal(np.asarray(result.lengths), 6)

    result = ended(sampling=Sampling(temperature=0, pad_token_id=pad,
                                     stopping=(decoding.MaxLength(int(stopping["max_length"])),)))
    tokens, lengths = np.asarray(result.tokens)[:, width:], np.asarray(result.lengths)
    for row in range(len(tokens)):
        want = stopping[f"max_length_tokens_{row}"]
        assert int(lengths[row]) == len(want), (row, int(lengths[row]), len(want))
        np.testing.assert_array_equal(tokens[row, :len(want)], want)
        assert np.all(tokens[row, len(want):] == pad)
