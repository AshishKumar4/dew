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
@pytest.mark.parametrize("kind", ["full", "window"])
def test_a_packed_prompts_continuation_reads_its_last_document_alone(kind):
    """A causal decoder prefilled with a packed prompt, documents A then B (`coordinates`' segments), then
    continued with no segments, as generation continues a prompt: two decode steps on the greedy tokens and
    a two-token call (a speculative replay) read B's keys alone, so their logits, the generated tokens'
    likelihoods among them, are the same bits whatever A holds (the cache's own document identity,
    `KVCache.documents`), under full attention and under a window the prompt fits."""
    kinds = {"sliding_attention": {"window": 12}} if kind == "window" else {"full_attention": {}}
    types = tuple(kinds) * TINY_DECODER["num_layers"]
    decoder = CausalTransformer(vocab_size=PACKED_VOCAB, **TINY_DECODER, num_kv_heads=2, dtype="float32",
                                layer_types=types, kinds=kinds)
    segments = jnp.asarray([[1] * 4 + [2] * 3])
    b = jax.random.randint(jax.random.key(1), (1, 3), 0, PACKED_VOCAB)
    params = decoder.init(jax.random.key(0), jnp.zeros((1, 7), jnp.int32))

    def continued(a):
        _, made = decoder.apply(params, 1, method=CausalTransformer.init_cache, mutable=["cache"])
        prompt = jnp.concatenate([a, b], axis=1)
        _, held = decoder.apply({**params, "cache": made["cache"]}, prompt, decode=True,
                                coordinates=coordinates(segments=segments), mutable=["cache"])
        cache, token, logits = held["cache"], None, []
        block, _ = decoder.apply({**params, "cache": cache}, jnp.asarray([[3, 5]]), decode=True,
                                 mutable=["cache"])
        logits.append(block)
        token = jnp.asarray([[7]])
        for _ in range(2):
            step, held = decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])
            cache, token = held["cache"], jnp.argmax(step[:, -1:], axis=-1)
            logits.append(step)
        return [np.asarray(x) for x in logits]

    first = continued(jax.random.randint(jax.random.key(2), (1, 4), 0, PACKED_VOCAB))
    other = continued(jax.random.randint(jax.random.key(3), (1, 4), 0, PACKED_VOCAB))
    for ours, theirs in zip(first, other, strict=True):
        assert ours.tobytes() == theirs.tobytes()


def test_a_looped_decoders_decode_step_holds_no_buffer_of_two_passes_cache():
    """A looped decoder's decode step (`Loop(3)` over its middle layers, and a residual-read loop of five
    evaluations walked by Heun's sampler) holds no buffer of two passes' cache entries in its compiled
    program, each pass reading and writing its own entries where they lie, and traces its looped layers in
    their first pass and once for every later one, one program's calls (`looping._Passes.form`'s `once`,
    `sampled`'s walk carrying its point and slope through them), a decoder whose training drops masks alike,
    as its decode draws none (its review): the same count for each loop (row 17288:
    a scan of the passes stacked every pass's cache into one buffer and back each token, most of a decode
    step; its review: the sampled walk traced each evaluation apart)."""
    from flax import linen as nn
    from model_support import decode_steps

    from dew.nn.backbones.decoder_block import DecoderBlock
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.telemetry import hlo

    traced = {}
    for name, loop, rates in (("fixed", Loop(3, layers=(1, 3)), {}),
                              ("heun", Loop(5, layers=(1, 3), step_norm=False, sampler="heun",
                                            rule=ResidualReads(1, TimeReads(3))), {}),
                              ("dropout", Loop(3, layers=(1, 3)), {"dropout_rate": 0.1})):
        decoder = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 4},
                                    dtype="float32", tie_embeddings=False, loop=loop, **rates)
        # Three rows, so no row count reads as the two later passes a stack of them would hold.
        ids = jax.random.randint(jax.random.key(4), (3, 9), 0, PACKED_VOCAB)
        params = decoder.init(jax.random.key(0), ids)
        made, step = decode_steps(decoder)
        cache = made(params, 3)
        held = {tuple(leaf.shape) for leaf in jax.tree.leaves(cache) if leaf.ndim >= 3}
        calls = traced.setdefault(name, [])

        def counted(next_fun, args, kwargs, context, calls=calls):
            calls.append(isinstance(context.module, DecoderBlock) and context.method_name == "__call__")
            return next_fun(*args, **kwargs)

        with nn.intercept_methods(counted):
            compiled = jax.jit(step, donate_argnums=1).lower(params, cache, ids[:, :1]).compile()
        stacked = [each.name for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)
                   if len(each.proto.shape.dimensions) > 1 and each.proto.shape.dimensions[0] == 2
                   and tuple(each.proto.shape.dimensions[1:]) in held]
        assert held and not stacked, (name, stacked)
    counts = {name: sum(calls) for name, calls in traced.items()}
    assert counts["fixed"] and counts["heun"] == counts["dropout"] == counts["fixed"], counts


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


@pytest.mark.parametrize("loop", ["block and coda", "shared cache"])
def test_a_looped_decoder_generates_at_each_count_of_its_passes_on_one_program(loop):
    """A looped decoder generating at a count of its loop's passes given per call (`generate`'s
    `loop_passes`, a traced count its prefill and every step run, each later pass switched on it and one
    past it leaving its cache as it stands, `looping._Passes.counted_passes`) draws at each count the
    greedy walk of its uncached forward at that count, every count on the one compiled program, a count a
    prompt's own among them: a block of two layers before a coda, the coda reading the state of the last
    pass the count reaches, and a block whose passes share one cache, its entries those the last pass the
    count reaches wrote (row 17291)."""
    from steady_state import steady_state

    from dew.nn.backbones.decoder_stack import Loop
    from dew.sampling import Sampling, generate

    loops = {"block and coda": Loop(3, layers=(0, 2), step_norm=False),
             "shared cache": Loop(3, step_norm=False, shared_cache=True)}
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=loops[loop])
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)

    def walk(count: int) -> np.ndarray:
        # The uncached forward at the count, its last logits' argmax a token at a time.
        tokens = prompts
        for _ in range(4):
            logits = model.apply(params, tokens, loop_passes=jnp.int32(count))
            tokens = jnp.concatenate([tokens, jnp.argmax(logits[:, -1], axis=-1)[:, None]], axis=1)
        return np.asarray(tokens)

    def drawn(count) -> np.ndarray:
        return np.asarray(generate(model, params, prompts, 4, key=jax.random.key(0),
                                   sampling=Sampling(temperature=0), loop_passes=count).tokens)

    np.testing.assert_array_equal(drawn(3), walk(3))
    with steady_state(allow=("host_to_device",)):
        later = [drawn(count) for count in (1, 2, [1, 3])]
    for count, tokens in zip((1, 2), later, strict=True):
        np.testing.assert_array_equal(tokens, walk(count))
    np.testing.assert_array_equal(later[-1], np.stack([walk(1)[0], walk(3)[1]]))


@pytest.mark.parametrize("cache", ["dense", "paged"])
def test_a_server_draws_each_request_at_its_own_count_of_a_looped_models_passes(cache):
    """A server of a looped decoder draws each request at the count of its loop's passes the request gives
    (`Server.submit`'s `loop_passes`), every pass where it gives none, as `generate` draws each row at its
    own: requests at other counts side by side over a dense cache, whose admitting step runs every slot's
    token and the prompts in one row, each token at its row's count, and over a pool of pages; a later
    round at other counts on the one program its first count compiled (row 17291)."""
    from steady_state import steady_state

    from dew.inference import TextGeneration
    from dew.inference.serving import PagedKV, Server
    from dew.nn.backbones.decoder_stack import Loop
    from dew.sampling import Sampling, generate

    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=Loop(3, layers=(0, 2), step_norm=False))
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    greedy = Sampling(temperature=0.0)
    server = Server.from_task(TextGeneration(model, params, sampling=greedy), slots=2, capacity=16,
                              **({"cache": PagedKV(page_size=4, pages=16)} if cache == "paged" else {}))

    def served(counts) -> np.ndarray:
        tickets = [server.submit(np.asarray(prompt), 4, key=0, loop_passes=count)
                   for prompt, count in zip(prompts, counts, strict=True)]
        server.run()
        drawn = [ticket.result().host() for ticket in tickets]
        return np.stack([each.tokens[0, each.prompt_width:] for each in drawn])

    def generated(counts) -> np.ndarray:
        return np.asarray(generate(model, params, prompts, 4, key=jax.random.key(0), sampling=greedy,
                                   loop_passes=list(counts)).tokens)[:, prompts.shape[1]:]

    np.testing.assert_array_equal(served((1, None)), generated((1, 3)))
    with steady_state(allow=("host_to_device", "device_to_host")):
        later = served((2, 1))
    np.testing.assert_array_equal(later, generated((2, 1)))
