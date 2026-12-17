"""Per-row cache progression through real attention, including paused rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER, attending

from dew.layout import coordinates
from dew.nn import programs
from dew.nn.backbones.causal_transformer import CausalTransformer

PACKED_VOCAB = 29
"""The packed continuation's vocabulary."""


@attending("xla")
@pytest.mark.parametrize("kind", ["full", "window", "qsa", "full, padded", "full, padded chunk"])
def test_a_packed_prompts_continuation_reads_its_last_document_alone(kind):
    """A causal decoder prefilled with a packed prompt, documents A then B (`coordinates`' segments), then
    continued with no segments, as generation continues a prompt: two decode steps on the greedy tokens and
    a two-token call (a speculative replay) read B's keys alone, so their logits, the generated tokens'
    likelihoods among them, are the same bits whatever A holds (the cache's own document identity,
    `KVCache.documents`), under full attention, under a window the prompt fits, under QSA keeping two
    windows of two keys (B's windows from its own first slot, its steps' kept keys B's alone), with the
    prompt padded by tokens of no document (segment 0, no other mask), and with the two-token call a chunk
    of one document padded so (its bound one document, `max_segments=1`), which the cache keeps none of:
    its continuation the same bits as that of the prompt or chunk whose padding a mask states (`valid`),
    B's keys read past it."""
    kinds = {"window": {"sliding_attention": {"window": 12}},
             "qsa": {"full_attention": {"mixer": {"class": "qsa_attention", "fields": {
                 "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4,
                 "indexer_compress_ratio": 2}}}}}.get(kind, {"full_attention": {}})
    types = tuple(kinds) * TINY_DECODER["num_layers"]
    decoder = CausalTransformer(vocab_size=PACKED_VOCAB, **TINY_DECODER, num_kv_heads=2, dtype="float32",
                                layer_types=types, kinds=kinds)
    b = jax.random.randint(jax.random.key(1), (1, 5), 0, PACKED_VOCAB)
    params = decoder.init(jax.random.key(0), jnp.zeros((1, 7), jnp.int32))

    def continued(a, padding=0, masked=False, chunk=False):
        segments = jnp.asarray([[1] * 4 + [2] * 3 + [0] * padding])
        _, made = decoder.apply(params, 1, method=CausalTransformer.init_cache, mutable=["cache"])
        prompt = jnp.concatenate([a, b[:, :3 + padding]], axis=1)
        laid = coordinates(segments=segments, valid=segments > 0 if masked else None)
        _, held = decoder.apply({**params, "cache": made["cache"]}, prompt, decode=True, coordinates=laid,
                                mutable=["cache"])
        cache, token, logits = held["cache"], None, []
        if chunk:
            # A chunk of one document padded by segment 0, its bound one document: it writes its two tokens
            # alone, so the steps after it continue B.
            ones = jnp.asarray([[1, 1, 0, 0]])
            laid = coordinates(segments=ones, valid=ones > 0 if masked else None, max_segments=1)
            block, held = decoder.apply({**params, "cache": cache}, jnp.asarray([[3, 5, 0, 0]]), decode=True,
                                        coordinates=laid, mutable=["cache"])
            cache = held["cache"]
            block = block[:, :2]
        else:
            block, _ = decoder.apply({**params, "cache": cache}, jnp.asarray([[3, 5]]), decode=True,
                                     mutable=["cache"])
        logits.append(block)
        token = jnp.asarray([[7]])
        for _ in range(2):
            step, held = decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])
            cache, token = held["cache"], jnp.argmax(step[:, -1:], axis=-1)
            logits.append(step)
        return [np.asarray(x) for x in logits]

    padding = 2 if kind == "full, padded" else 0
    chunk = kind == "full, padded chunk"
    a = jax.random.randint(jax.random.key(2), (1, 4), 0, PACKED_VOCAB)
    first = continued(a, padding, chunk=chunk)
    other = continued(jax.random.randint(jax.random.key(3), (1, 4), 0, PACKED_VOCAB), padding, chunk=chunk)
    for ours, theirs in zip(first, other, strict=True):
        assert ours.tobytes() == theirs.tobytes()
    if padding or chunk:
        for ours, masked in zip(first, continued(a, padding, masked=True, chunk=chunk), strict=True):
            assert ours.tobytes() == masked.tobytes()


def test_an_unnamed_cached_continuation_takes_a_named_flash_route_on_a_hopper():
    """A bf16 decoder's two-token cached call naming no documents (a prompt's continuation, a speculative
    replay's), FlashAttention named (`generation.chosen`) on a Hopper: the call's row holds its one document
    and its earlier ones as one more (`cached_documents`, `cached_segments`), a bound Flash's packed
    sequences read, so its attention is Flash's launch, where a row's documents left unbounded refused it
    (`document_bound`)."""
    from dew.nn.kernels import generation

    decoder = CausalTransformer(vocab_size=PACKED_VOCAB, **TINY_DECODER, num_kv_heads=2, dtype="bfloat16")
    params = jax.eval_shape(decoder.init, jax.random.key(0), jnp.zeros((1, 7), jnp.int32))
    cache = jax.eval_shape(lambda params: decoder.apply(params, 1, method=CausalTransformer.init_cache,
                                                        mutable=["cache"])[1]["cache"], params)

    def continued(params, cache, ids):
        return decoder.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    with generation.assumed("sm90"), generation.chosen(attention="flash"):
        traced = jax.make_jaxpr(continued)(params, cache, jnp.zeros((1, 2), jnp.int32))
    launches = [eq for eq in programs.equations(traced.jaxpr)
                if eq.primitive.name == "ffi_call" and "flash" in str(eq.params.get("target_name"))]
    assert len(launches) == TINY_DECODER["num_layers"], launches


def _kernels_branched(jaxpr) -> tuple[int, int]:
    """How many native Pallas kernels (`programs.NATIVE_KERNELS`) `jaxpr` stages, at any depth outside the
    kernels' own bodies (`programs.bodies`), and how many of those sit in the branches of a `cond` the
    program takes as it runs: one whose index no `platform_index` gives (a lowering's choice of platform)."""
    produced = {var: equation for equation in jaxpr.eqns for var in equation.outvars}
    staged = branched = 0
    for equation in jaxpr.eqns:
        staged += equation.primitive in programs.NATIVE_KERNELS
        index = (produced.get(equation.invars[0])
                 if equation.invars and programs.computed(equation.invars[0]) else None)
        platform = index is not None and index.primitive.name == "platform_index"
        runs = equation.primitive.name == "cond" and not platform
        for body in programs.bodies(equation):
            found, within = _kernels_branched(body)
            staged += found
            branched += found if runs else within
    return staged, branched


