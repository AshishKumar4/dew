"""Key runs (`AttentionMetadata.key_runs`, the template's spans' `runs`): each query's key intervals, whose
union it reads, in place of a pairwise mask. The decision layout's runs (`dew.decision.model.key_runs`) read
exactly what its pairwise mask reads, causal or not, over packed rows and padding; a layer reading them
computes what it computes over that mask, a windowed layer windowing each run over the key positions, whose
places restart at each option (a mixer that reads no runs refuses them: `test_mixers`).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER

from dew.batch import coordinates
from dew.decision.layout import _parallel
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.backbones.causal_transformer import CausalTransformer

VOCAB = 37


def layout(rows: list[list[tuple[int, int, int, int]]], length: int) -> tuple[np.ndarray, ...]:
    """Rows of packed decision documents, each `(prefix, options, width, suffix)` tokens, then padding:
    their `slots`, `segments` and `positions` `[B, length]`, as `layout._parallel` lays a document out (its
    places restart at each option, the suffix after the widest)."""
    slots, segments, positions = (np.zeros((len(rows), length), np.int32) for _ in range(3))
    for row, documents in enumerate(rows):
        at = 0
        for number, (prefix, options, width, suffix) in enumerate(documents, start=1):
            size = prefix + options * width + suffix
            spans = [(prefix + k * width, prefix + (k + 1) * width) for k in range(options)]
            places, held = _parallel(spans, size)
            slots[row, at:at + size], positions[row, at:at + size] = held, places
            segments[row, at:at + size] = number
            at += size
        # Padding continues the last place, as a packed window pads.
        positions[row, at:] = np.arange(length - at) + (positions[row, at - 1] + 1 if at else 0)
    return slots, segments, positions


def dense(runs: np.ndarray, keys: int) -> np.ndarray:
    """The keys `runs` `[B, Q, R, 2]` let each query read, `[B, Q, keys]`."""
    index = np.arange(keys)[None, None, :, None]
    return np.any((index >= runs[:, :, None, :, 0]) & (index < runs[:, :, None, :, 1]), axis=-1)


def model(**kinds):
    """A two-layer float32 decoder of the kinds `kinds` names, in turn, on xla's kernel."""
    types = tuple(kinds) * (TINY_DECODER["num_layers"] // len(kinds))
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "dtype": "float32", "layer_types": types,
                                "kinds": kinds})


PROMPT, CALL = 6, 4
"""A cached call of four tokens after a prompt of six."""


def _prefilled(decoder, rows: int, call: int):
    """`decoder`'s parameters, its cache after a prompt of `PROMPT` tokens a row prefilled in one cached call,
    and a block of `call` tokens a row to call it with."""
    prompt = jax.random.randint(jax.random.key(0), (rows, PROMPT), 0, VOCAB)
    block = jax.random.randint(jax.random.key(2), (rows, call), 0, VOCAB)
    params = decoder.init(jax.random.key(1), prompt)
    _, made = decoder.apply(params, rows, method=CausalTransformer.init_cache, mutable=["cache"])
    _, prefilled = decoder.apply({**params, "cache": made["cache"]}, prompt, decode=True, mutable=["cache"])
    return params, prefilled["cache"], block


@pytest.mark.parametrize("kinds", [{"full_attention": {}}, {"sliding_attention": {"window": 2}},
                                   {"chunked_attention": {"chunk": 3}}], ids=["full", "window", "chunk"])
def test_a_cached_call_reads_its_runs_and_its_keys_validity_as_the_mask_they_mean(kinds):
    """A cached call's key runs, the prompt's keys in the cache and the call's own, whose key positions
    restart between the two runs, beside its keys' validity with a gap inside each run, computes what it
    computes under the mask the runs and the validity mean, as a pairwise mask beside that validity does,
    bitwise on the one kernel (xla's), a windowed
    layer windowing each run over its own positions from the queries' (Block-SFT's denoising pass, row
    1538). A layer naming the template traces it on an A100, where the template refuses a mask by its
    inherent limit: the call builds none. A chunked layer counts the call's queries at their own places."""
    from dew.nn.kernels import generation

    decoder = model(**kinds)
    rows, slots = 2, TINY_DECODER["max_seq_len"]
    params, cache, block = _prefilled(decoder, rows, CALL)
    runs = jnp.broadcast_to(jnp.asarray([[0, PROMPT], [PROMPT, PROMPT + CALL]])[None, None],
                            (rows, CALL, 2, 2))
    places = jnp.concatenate([jnp.arange(PROMPT), jnp.arange(CALL), jnp.arange(slots - PROMPT - CALL)])
    places = jnp.broadcast_to(places, (rows, slots))
    valid = np.zeros((rows, slots), bool)
    valid[:, :PROMPT + CALL] = True
    valid[0, 2], valid[1, PROMPT + 1] = False, False
    seen = dense(np.asarray(runs), slots) & valid[:, None, :]

    def read(model, **visibility):
        return model.apply({**params, "cache": cache}, block, decode=True, mutable=["cache"],
                           coordinates=coordinates(block.shape, positions=jnp.broadcast_to(jnp.arange(CALL),
                                                                                           block.shape)),
                           attention_key_positions=places, method=CausalTransformer.hidden_states,
                           **visibility)[0]

    spanned = {"attention_key_runs": runs, "attention_key_valid": jnp.asarray(valid)}
    masked = read(decoder, attention_pairwise_mask=jnp.asarray(seen))
    np.testing.assert_array_equal(np.asarray(read(decoder, **spanned)), np.asarray(masked))
    # A pairwise mask takes the keys' validity too.
    paired = read(decoder, attention_pairwise_mask=jnp.asarray(dense(np.asarray(runs), slots)),
                  attention_key_valid=jnp.asarray(valid))
    np.testing.assert_array_equal(np.asarray(paired), np.asarray(masked))
    if "chunked_attention" in kinds:
        return
    template = decoder.clone(dtype=jnp.bfloat16)
    with generation.assumed("sm80"), generation.chosen(attention="template"):
        jax.eval_shape(lambda: read(template, **spanned))


@pytest.mark.parametrize("runs", [
    jnp.zeros((4, 2, 3), jnp.int32), jnp.zeros((3, 2, 2), jnp.int32), jnp.zeros((2, 4, 2, 2, 2), jnp.int32),
    jnp.zeros((3, 4, 1, 2), jnp.int32), jnp.asarray([[0.5, 1.9]], jnp.float32)],
    ids=["no pair", "three queries for four", "rank five", "three rows for two", "fractions"])
def test_runs_of_no_form_it_reads_are_refused(runs):
    """Key runs of none of the integer forms `[B, Q, R, 2]`, `[Q, R, 2]`, `[R, 2]` over the call's two rows
    of four queries (a last axis not a pair, three queries for four, a rank of five, three rows for two,
    fractions a cast would truncate) are refused, never read as rows or rounded (row 12701, review of
    #4035)."""
    query = jnp.zeros((2, 4, 4, 8), jnp.float32)
    key = jnp.zeros((2, 4, 2, 8), jnp.float32)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(query, key, key, causal=True, key_runs=runs, implementation="reference")
