"""A QSA layer's decode over the windows its cache keeps (`dew.nn.qsa.closed_windows`, row 17287): each step
keeps the keys a selection over its whole cache keeps, and a decoder and a server draw through it on par with
their full forwards."""
import contextlib
import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import allocated_cache, attending, initialized
from reference_error import assert_as_exact, assert_rows_near
from serving_support import (
    Served,
    assert_drawn_alone,
    assert_served_as_exact,
    assert_served_through_its_cache_as_exact,
    served,
)
from test_causal_transformer import decoded_against_full, drawn, float64, tiny as decoder

from dew.inference import TextGeneration
from dew.inference.serving_caches import DenseKV, PagedKV
from dew.layout import Forks, coordinates
from dew.nn.kv_cache import KVCache, write_cache
from dew.nn.qsa import (
    QSA,
    QSAIndexer,
    call_starts,
    closed_windows_compact,
    window_keys,
    window_means,
    window_slots,
)
from dew.nn.rope import LongRopeScaling
from dew.registry import mixers
from dew.sampling import Sampling, Speculative

QSA_FIELDS = {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4, "indexer_compress_ratio": 2}
"""A layer keeping two windows of two keys and its unfinished prefix: it discards a document's keys from six
on."""

SEEDS = {"qsa forks of a prefix, cached": 16, "qsa forks of a prefix, cached, a key hidden": 16,
         "qsa forks of a prefix, uncached": 16, "qsa forks of a prefix, uncached, a key hidden": 16,
         "served qsa, float8": 16, "served qsa, float8 over pages": 16,
         "qsa cached decode": 16, "qsa cached decode, projected sinks": 16, "qsa cached decode, paged": 16,
         "qsa cached decode, longrope past its switch": 16, "qsa cached decode, 33 slots": 16,
         "qsa cached decode, 33 slots in pages of 3": 16, "qsa blocked decode": 16,
         "qsa blocked decode, gated and paged": 16, "qsa blocked decode of eight, packed": 16,
         "served qsa": 16, "served qsa, paged": 16, "served qsa, paged in pieces": 16,
         "served qsa, paged, its prefixes shared": 16,
         "served qsa, paged in threes, its prefixes shared": 16,
         "served qsa, prompts within its budget": 16,
         "served qsa, paged, its prefix spilled to the host and read back": 16,
         "qsa packed documents, cached past its slots": 16, "qsa hidden key, decoded": 16,
         "qsa hidden key, blocks of four": 16, "qsa hidden key, blocks of eight": 16,
         "qsa every key hidden, decoded": 16}
"""Check 1's declared seeds for each site of the file."""


def test_a_qsa_decoders_gathered_loop_over_packed_documents_traces_in_its_explicit_region():
    """A two-layer QSA decoder (windows of two, a budget of four) looped twice over both layers, gathered
    (`Loop.gathered`: its passes inside a region where every mesh axis is Explicit, its rows on fsdp), over
    rows of packed documents (`segment_ids`), its training step traced for four assumed H100s as a run's step
    traces: it traces, where the documents' runs, their windows and each query's last complete window
    (`document_windows`, `qsa._tail_starts`) formed their row constants unplaced beside the region's
    row-placed ids and refused to."""
    from test_frontier_composition import SEQ, SHAPE

    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    mixer = mixers.build("qsa_attention", **QSA_FIELDS)
    model = CausalTransformer(**{**SHAPE, "num_layers": 2, "mixer": mixer,
                                 "loop": Loop(2, layers=(0, 2), gathered=True)})
    mesh = MeshSpec(fsdp=4).build(compile_only_gpus("sm90", 4)).abstract_mesh
    ids = jax.ShapeDtypeStruct((4, SEQ), jnp.int32)
    drawn = jax.eval_shape(model.init, jax.random.key(0), ids)
    tree = nn.unbox(drawn)
    rest = {name: value for name, value in tree.items() if name != "params"}

    def loss(params, rest, ids, segments):
        logits = jnp.asarray(model.apply({**rest, "params": params}, ids, segment_ids=segments, train=True))
        return jnp.mean(logits.astype(jnp.float32))

    contexts = (jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
                boxed(boxed_axes(drawn)), placing(Layout(min_shard=1)), generation.assumed("sm90"))
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        traced = jax.jit(jax.grad(loss)).trace(tree["params"], rest, ids, ids)
    assert jax.tree.leaves(traced.out_info)


def cached(spec: QSA, blocks, firsts, starts, keys, documents, slots, turn, indexer: QSAIndexer):
    """A dense cache's window keys (`window_keys`, turned by `turn`), their first slots and its slots'
    documents' first slots, as a store keeps them (`KVStore.put_entries`), after a call writing keys at
    `slots`, and the call's keys' starts."""
    ratio, total = spec.indexer_compress_ratio, documents.shape[1]
    first = jnp.min(jnp.where(slots >= 0, slots, total), axis=1, keepdims=True)
    at = call_starts(slots, jnp.take_along_axis(documents, jnp.maximum(slots, 0), axis=1),
                     jnp.take_along_axis(documents, jnp.maximum(slots - 1, 0), axis=1),
                     jnp.take_along_axis(starts, jnp.clip(first - 1, 0, total - 1), axis=1))
    closing = closed_windows_compact(spec, slots, at)
    raw = jnp.take_along_axis(keys, window_slots(spec, closing)[..., None], axis=1)
    written = window_keys(indexer, window_means(raw.reshape(*closing.shape, ratio, -1)), closing, turn)
    entries = jnp.where(closing >= 0, closing // ratio, -1)
    return (write_cache(blocks, written, entries), write_cache(firsts, closing, entries),
            write_cache(starts, at, slots), at)


@attending("reference")
@pytest.mark.parametrize("label", ["qsa cached decode", "qsa cached decode, projected sinks",
                                   "qsa cached decode, paged", "qsa cached decode, longrope past its switch",
                                   "qsa cached decode, 33 slots",
                                   "qsa cached decode, 33 slots in pages of 3"])
def test_a_qsa_decoder_decodes_on_par_with_its_full_passes(label):
    """A decoder of QSA layers over a cache of 32 slots, prefilled with three tokens and stepped through
    thirteen more, its steps reading only the keys they keep (`_kept_read`), with sinks its queries project
    or none, its cache dense or in pages of 8 (its keys, values, indexer keys and windows each in its row's
    pages, read through their tables), or under LongRoPE switching its factors at 16 tokens, prefilled with
    17 (each window its prompt closes turned at the factors its prompt's keys take, the long ones, as a full
    pass turns them, where the windows' own places took the short ones) and stepped to 24; or over 33 slots,
    its capacity ending inside a window that takes no entry, dense or in pages of 3 that windows of two
    span (each window's entry in its first slot's page): on par with its full passes at each width (check 1,
    `decoded_against_full`), each discarding a window from six keys on."""
    longrope = "longrope" in label
    scaling = (LongRopeScaling(short_factor=(1.0,) * 4, long_factor=(2.0, 3.0, 4.0, 5.0),
                               original_max_position_embeddings=16) if longrope else None)
    page = 3 if "pages of 3" in label else 8 if "paged" in label else None
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS, projected_sinks="sinks" in label),
                    max_seq_len=33 if "33 slots" in label else 32, kv_cache=KVCache(page_size=page),
                    rope_scaling=scaling)
    decoded_against_full(model, 17 if longrope else 3, label, SEEDS[label], length=24 if longrope else 16,
                         batch=4)


@attending("reference")
@pytest.mark.parametrize("label", ["qsa blocked decode", "qsa blocked decode, gated and paged",
                                   "qsa blocked decode of eight, packed"])
def test_a_qsa_decoders_cached_calls_of_four_tokens_are_on_par_with_its_full_passes(label):
    """A decoder of QSA layers over 32 slots, prefilled with three tokens and continued by cached calls of
    four (a speculative block's verify, row 17377), each query reading the keys it keeps alone (`_kept_read`:
    `[B, 4, K]` gathered, where the call masked `[B, 4, 32]` and scored every slot), its output gated or not,
    its cache dense or in pages of 8, or by calls of eight, whose kept keys outnumber a row's slots, each
    query's selection packed as bits over the row's keys (`_bits_kept`): on par with its full passes (check
    1), its queries discarding windows from six keys on."""
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=32,
                    kv_cache=KVCache(page_size=8) if "paged" in label else KVCache(),
                    output_gate="gated" in label)
    prompt, block, length = 3, 8 if "eight" in label else 4, 19

    def blocked(params, ids):
        cache = allocated_cache(model, params, ids.shape[0])
        out, held = model.apply({**params, "cache": cache}, ids[:, :prompt], decode=True, mutable=["cache"])
        logits = [out[:, -1:]]
        for begin in range(prompt, length, block):
            out, held = model.apply({**params, "cache": held["cache"]}, ids[:, begin:begin + block],
                                    decode=True, mutable=["cache"])
            logits.append(out)
        return jnp.concatenate(logits, axis=1)

    def full(model):
        return jax.jit(lambda params, ids: model.apply(params, ids)[:, prompt - 1:])

    assert_as_exact(jax.jit(blocked), full(model), drawn(model, batch=4, length=length), label,
                    seeds=SEEDS[label], truth_fn=full(float64(model)))


SERVED = {
    "served qsa": ((Served(7), Served(5), Served(9)), {"slots": 4, "capacity": 64}, {}),
    "served qsa, paged": ((Served(7), Served(5), Served(9)),
                          {"slots": 4, "capacity": 64, "cache": PagedKV(page_size=4, pages=48)}, {}),
    "served qsa, paged in pieces": ((Served(7), Served(5), Served(9)),
                                    {"slots": 4, "capacity": 64, "cache": PagedKV(page_size=4, pages=48),
                                     "chunk": 3}, {}),
    # A repeat shares its prompt's full pages before its last token's: eight tokens of pages of 4, nine of
    # pages of 3; the prompt flipped at its tenth token as many.
    "served qsa, paged, its prefixes shared": (
        (Served(12), Served(12), Served(12, flipped=(9,))),
        {"slots": 2, "capacity": 32, "cache": PagedKV(page_size=4, pages=20, prefix_cache=True)},
        {"hits": (0, 8, 16)}),
    "served qsa, paged in threes, its prefixes shared": (
        (Served(12), Served(12), Served(12, flipped=(9,))),
        {"slots": 2, "capacity": 24, "cache": PagedKV(page_size=3, pages=20, prefix_cache=True)},
        {"hits": (0, 9, 18)}),
    # Two rows' 16 pages the whole pool: the first prompt's shared pages leave for the host while two prompts
    # of another first token decode, and its repeat reads them back.
    "served qsa, paged, its prefix spilled to the host and read back": (
        (Served(12), Served(10, flipped=(0,)), Served(11, flipped=(0,)), Served(12)),
        {"slots": 2, "capacity": 32,
         "cache": PagedKV(page_size=4, pages=16, prefix_cache=True, host_pages=8)},
        {"rounds": (1, 2, 1)}),
    # Prompts within a budget of 64 keys at their bucket's width of 64, their rows drawing past it.
    "served qsa, prompts within its budget": ((Served(40), Served(33)), {"slots": 4, "capacity": 128},
                                              {"budget": 30}),
}
"""Each served QSA scenario: its requests, its server's options and `assert_served_as_exact`'s own."""


@attending("reference")
@pytest.mark.parametrize("label", list(SERVED))
def test_a_server_of_qsa_layers_admits_narrow_prefills_into_its_rows_and_draws_as_a_full_forward(label):
    """A server of four rows over a QSA decoder, its prompts admitted in the step its rows decode in (a mixed
    step: its decoding rows each reading the keys it keeps, its prompts' queries their selections as bits),
    whole or in pieces of 3, its rows' windows kept in its cache as their prompts and draws close them, the
    cache dense or a pool of pages of 4 its rows share; or two rows whose pool of pages of 4, or of 3 that
    windows of two span, shares full pages of their prompts' (`prefix_cache`), a repeated prompt's indexer
    keys, places, starts and windows read off the pages it shares as its keys are (`POOLED`), each window in
    the page its last key closes it in; or whose pages a prefix leaves for a host tier, two other rows
    filling the pool, and its repeat reads back into pages of their own (`Transfers`, `pages_read`); or
    prompts within a budget of 64 keys (16 windows of four) over a resident cache of 128 slots, prefilled at
    their bucket's width of 64, whose queries see all its windows, their rows drawing past the budget
    (`_indexed`): every request draws what it draws alone, its likelihoods on par with a full forward
    (check 1, `assert_served_as_exact`)."""
    requests, serving, given = SERVED[label]
    within = "within" in label
    fields = {**QSA_FIELDS, "indexer_budget": 64, "indexer_compress_ratio": 4} if within else QSA_FIELDS
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=serving["capacity"])
    task = TextGeneration(model, initialized(model))
    assert_served_as_exact(task, requests, label, serving=serving, seeds=(SEEDS[label],) * 2,
                           **{"budget": 8, **given})


def _indexer_calls(model, params, tokens) -> int:
    """The times `model`'s full forward over `tokens` runs a QSA indexer."""
    ran = []

    def counting(call, args, kwargs, context):
        if isinstance(context.module, QSAIndexer) and context.method_name == "__call__":
            ran.append(context.module.path)
        return call(*args, **kwargs)

    with nn.intercept_methods(counting):
        jax.eval_shape(model.apply, params, tokens)
    return len(ran)


@attending("reference")
def test_a_loops_later_passes_read_the_keys_its_first_pass_chose():
    """`Loop.share_selection`: a looped QSA block's indexers run once a layer, as in one pass, over the same
    weights; the loop computes what it computes without it where every query sees no more keys than its
    budget, and something else past it; its cached calls choose as its full forward does, a token at a time;
    and its server, its prompts in pieces beside rows that decode blocks its loop's first pass drafts, over
    pages its prompts share, draws what it draws alone. A loop over no layer that chooses its keys is
    refused."""
    from serving_support import assert_drawn_alone, served

    from dew.inference.serving import Server
    from dew.nn.backbones.decoder_stack import Loop
    from dew.sampling import Speculative

    own = Loop(3, step_norm=False)
    shared = dataclasses.replace(own, share_selection=True)

    def looped(loop: Loop, budget: int = QSA_FIELDS["indexer_budget"]):
        return decoder(mixer=mixers.build("qsa_attention", **{**QSA_FIELDS, "indexer_budget": budget}),
                       loop=loop, max_seq_len=64)

    model = looped(shared)
    params = initialized(looped(own))
    assert jax.tree.map(jnp.shape, initialized(model)) == jax.tree.map(jnp.shape, params)
    tokens = jax.random.randint(jax.random.key(1), (2, 24), 1, model.vocab_size)

    def scored(loop: Loop, budget: int) -> np.ndarray:
        return np.asarray(jax.jit(looped(loop, budget).apply)(params, tokens))

    def indexed(loop: Loop) -> int:
        return _indexer_calls(looped(loop), params, tokens)

    assert indexed(shared) == indexed(dataclasses.replace(own, steps=1)) < indexed(own)
    assert_rows_near(scored(shared, 24), scored(own, 24), "a loop within its budget", scaled=1e-5)
    assert not np.array_equal(scored(shared, 4), scored(own, 4))

    lone = TextGeneration(model, params, sampling=Sampling(temperature=0, pad_token_id=0))
    prompt = [1 + place % 7 for place in range(12)]
    alone = lone([prompt], 9, key=0).host().tokens
    likeliest = jax.jit(model.apply)(params, jnp.asarray(alone)).argmax(-1)
    np.testing.assert_array_equal(alone[:, 12:], likeliest[:, 11:-1])
    requests = [(prompt, 9), ([3, 5], 12), ([*prompt[:9], 6], 7), (prompt, 5)]
    drafting = dataclasses.replace(lone, sampling=dataclasses.replace(
        lone.sampling, strategy=Speculative(block=4, draft_passes=1)))
    server = Server.from_task(drafting, slots=2, capacity=64, admission=1, chunk=5,
                              cache=PagedKV(page_size=4, pages=40, prefix_cache=True))
    assert_drawn_alone(served(server, requests), lone, requests)
    assert server.prefix_hits

    with pytest.raises(ValueError):
        decoder(loop=shared).init(jax.random.key(0), tokens)


@attending("reference")
def test_a_loops_parallel_qsa_branch_reads_the_selection_its_first_pass_chose():
    """`Loop.share_selection` over parallel layers (`ParallelMixer`) whose QSA branch runs beside attention:
    the branch's indexer runs once a layer, as in one pass, its selection published under its own name
    beneath its layer's (`ParallelMixer.pass_selection_names`), and the loop computes what it computes
    without it where every query sees no more keys than its budget, where a parallel layer shared no
    selection and a loop of it sharing one was refused (the Pass-1 audit's trait forwarding)."""
    from dew.nn.backbones.decoder_stack import Loop

    own = Loop(3, step_norm=False)
    shared = dataclasses.replace(own, share_selection=True)

    def looped(loop: Loop, budget: int = QSA_FIELDS["indexer_budget"]):
        branches = [{"name": "attention", "mixer": {"class": "attention", "fields": {}}},
                    {"name": "qsa", "mixer": {"class": "qsa_attention",
                                              "fields": {**QSA_FIELDS, "indexer_budget": budget}}}]
        return decoder(mixer=mixers.build("parallel", branches=branches), loop=loop, max_seq_len=64)

    params = initialized(looped(own))
    tokens = jax.random.randint(jax.random.key(1), (2, 24), 1, looped(own).vocab_size)

    def scored(loop: Loop, budget: int) -> np.ndarray:
        return np.asarray(jax.jit(looped(loop, budget).apply)(params, tokens))

    def indexed(loop: Loop) -> int:
        return _indexer_calls(looped(loop), params, tokens)

    assert indexed(shared) == indexed(dataclasses.replace(own, steps=1)) < indexed(own)
    assert_rows_near(scored(shared, 24), scored(own, 24), "a parallel loop within its budget", scaled=1e-5)


@attending("reference")
@pytest.mark.parametrize("label", ["served qsa, float8", "served qsa, float8 over pages"])
def test_a_server_of_qsa_layers_scores_its_draws_over_a_float8_cache_as_its_rounding_does(label):
    """A server of two rows over a QSA decoder whose cache stores its keys and values as float8 codes and
    scales, dense or a pool of pages of 4: its draws score on par with the decoder's own cached decode of them
    through a cache of the same format, each held to the float64 forward that reads the codes and scales its
    cache held (check 1, `assert_served_through_its_cache_as_exact`); its indexer's keys, places and windows
    kept beside the codes at their own width, its kept keys read dequantized (`KVStore.gather`)."""
    layout = KVCache(quantized="float8_e4m3fn", **({"page_size": 4, "pages": 24} if "pages" in label else {}))
    cache = PagedKV(layout=layout, prefix_cache=False) if "pages" in label else DenseKV(layout)
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=64)
    assert_served_through_its_cache_as_exact(TextGeneration(model, initialized(model)),
                                             (Served(7), Served(5), Served(9)), label,
                                             serving={"slots": 2, "capacity": 64, "cache": cache}, budget=8,
                                             seeds=SEEDS[label])


@pytest.mark.parametrize("label", ["qsa hidden key, decoded", "qsa hidden key, blocks of four",
                                   "qsa hidden key, blocks of eight", "qsa every key hidden, decoded"])
def test_a_qsa_decoder_hiding_a_key_decodes_on_par_with_its_full_pass(label):
    """Row 17613: a decoder of QSA layers over 32 slots past its budget (windows of two, two kept), each call
    hiding its third key from every query (`attention_key_valid`), prefilled with ten tokens and continued a
    token at a time (its decode step's kept keys gathered), or by cached calls of four (each query's kept
    keys gathered) or of eight (its selections packed as bits): on par with its full pass hiding the same
    key (check 1), whose windows pool the keys it sees (`qsa_bits`), as the cached calls' do (`_seen`),
    where they pooled the cache's windows, the hidden key among them, or refused the validity. Hiding every
    key, each query sees none: its attention zero, as the full pass's, where a decode step read its slot 0's
    value (its gather of no key)."""
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=32)
    prompt, length = 10, 18
    block = 1 if "decoded" in label else 8 if "eight" in label else 4

    def hidden(rows: int, keys: int):
        if "every" in label:
            return jnp.zeros((rows, keys), bool)
        return jnp.ones((rows, keys), bool).at[:, 2].set(False)

    def blocked(params, ids):
        rows = ids.shape[0]
        cache = allocated_cache(model, params, rows)
        out, held = model.apply({**params, "cache": cache}, ids[:, :prompt], decode=True,
                                attention_key_valid=hidden(rows, 32), mutable=["cache"])
        logits = [out[:, -1:]]
        for begin in range(prompt, length, block):
            out, held = model.apply({**params, "cache": held["cache"]}, ids[:, begin:begin + block],
                                    decode=True, attention_key_valid=hidden(rows, 32), mutable=["cache"])
            logits.append(out)
        return jnp.concatenate(logits, axis=1)

    def full(model):
        return jax.jit(lambda params, ids: model.apply(
            params, ids, attention_key_valid=hidden(*ids.shape))[:, prompt - 1:])

    assert_as_exact(jax.jit(blocked), full(model), drawn(model, batch=4, length=length), label,
                    seeds=SEEDS[label], truth_fn=full(float64(model)))


@attending("reference")
def test_a_cached_qsa_prefill_of_packed_documents_reads_each_documents_own_keys():
    """A QSA decoder's cached prefill of two packed documents over 16 slots, windows of four and one kept
    (`[A, A, A, B, B, B, B]`: its queries' kept keys, seven of seven, past the row's slots, so its selections
    are packed as bits, `_bits_kept`): B opens off the windows' parity, so its first window's entry (its first
    slot over the ratio) names A's keys too, and its logits are those of B prefilled alone (check 1), its
    bits each query's own document's (`piece_bits`' documents), where they took A's keys."""
    label = "qsa packed documents, cached past its slots"
    fields = {**QSA_FIELDS, "indexer_budget": 4, "indexer_compress_ratio": 4}
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=16)
    segments = jnp.asarray([[1, 1, 1, 2, 2, 2, 2]], jnp.int32)
    laid = coordinates(segments=segments, valid=segments > 0, max_segments=2,
                       positions=jnp.asarray([[0, 1, 2, 0, 1, 2, 3]], jnp.int32))

    def packed(params, ids):
        cache = allocated_cache(model, params, ids.shape[0])
        out, _ = model.apply({**params, "cache": cache}, ids, decode=True, coordinates=laid,
                             mutable=["cache"])
        return out[:, 3:]

    def alone(model):
        def run(params, ids):
            cache = allocated_cache(model, params, ids.shape[0])
            out, _ = model.apply({**params, "cache": cache}, ids[:, 3:], decode=True, mutable=["cache"])
            return out

        return jax.jit(run)

    assert_as_exact(jax.jit(packed), alone(model), drawn(model, batch=1, length=7), label,
                    seeds=SEEDS[label], truth_fn=alone(float64(model)))


# Cached and uncached, each key seen and one hidden, each once.
@pytest.mark.parametrize("cached, hidden", [(True, True), (False, False)],
                         ids=["cached-a-key-hidden", "uncached-every-key"])
def test_qsa_forks_of_a_prefix_pool_their_windows_apart(cached, hidden):
    """Row 17744: a QSA decoder keeping one window of two (budget 2, ratio 2) over forks (`dew.batch.Forks`)
    of a one-token prefix, cached before the call or a document of its own: a fork of one token and one of
    four, the second's second key hidden from the call or not (`attention_key_valid`). The second fork's
    logits are those of a row of the prefix and it alone (check 1), its blocks its own keys' along its
    prefix's (`qsa_selection`, each block named by its last key), where blocks numbered over the row in slot
    order pooled the prefix's key, the first fork's and the second's first into one, so its queries kept
    every key, past their budget."""
    label = f"qsa forks of a prefix, {'cached' if cached else 'uncached'}{', a key hidden' if hidden else ''}"
    fields = {**QSA_FIELDS, "indexer_budget": 2, "indexer_compress_ratio": 2}
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=32)
    # The prefix, the first fork's token and the second's four: cached, the forks at slots 1 and 2 to 5, each
    # continuing the cache; uncached, the prefix a document the forks continue.
    segments = jnp.asarray([[1, 2, 2, 2, 2]] if cached else [[1, 2, 3, 3, 3, 3]], jnp.int32)
    parents = np.asarray([[0, 0]] if cached else [[0, 1, 1]], np.int32)
    forks = Forks(jnp.asarray(parents), depth=Forks.depth_of(parents), held=Forks.held_of(parents))
    valid = segments > 0
    laid = dataclasses.replace(coordinates(
        segments=segments, valid=valid, max_segments=parents.shape[1],
        positions=forks.positions(segments, jnp.asarray([1], jnp.int32) if cached else None, valid)),
        forks=forks)

    def hiding(keys, slot):
        # The second fork's second key's slot hidden from every query.
        return jnp.ones((1, 32 if cached else keys), bool).at[0, slot].set(False) if hidden else None

    def called(model, params, ids, keys, laid=None):
        if not cached:
            return model.apply(params, ids, coordinates=laid, attention_key_valid=keys)
        cache = allocated_cache(model, params, ids.shape[0])
        _, held = model.apply({**params, "cache": cache}, ids[:, :1], decode=True, mutable=["cache"])
        out, _ = model.apply({**params, "cache": held["cache"]}, ids[:, 1:], decode=True, coordinates=laid,
                             attention_key_valid=keys, mutable=["cache"])
        return out

    def forked(params, ids):
        return called(model, params, ids, hiding(6, 3), laid)[:, 1 if cached else 2:]

    def alone(model):
        def run(params, ids):
            out = called(model, params, jnp.concatenate([ids[:, :1], ids[:, 2:]], axis=1), hiding(5, 2))
            return out if cached else out[:, 1:]

        return jax.jit(run)

    assert_as_exact(jax.jit(forked), alone(model), drawn(model, batch=1, length=6), label,
                    seeds=SEEDS[label], truth_fn=alone(float64(model)))


def test_a_draft_that_chooses_its_keys_once_leaves_a_greedy_requests_tokens_its_own():
    """Blocks whose prediction depth chooses its keys once (`Speculative.share_selection`): the first step it
    drafts keeps what a step alone does, and each after it that and the token it was fed; and a greedy
    request, served beside another, draws the tokens the model draws one a step, each verified under its own
    choice. A draft of a loop's own passes, which runs no prediction depth, is refused one, and so is a model
    whose prediction depth attends over every key."""
    from jax.experimental import checkify

    from dew.inference.serving import Server
    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=64,
                    num_nextn_predict_layers=1)
    variables = initialized(model, jnp.ones((1, 4), jnp.int32))
    prompts = np.random.default_rng(0x9A5).integers(1, model.vocab_size, (2, 14)).astype(np.int32)

    def drafted(prompts):
        """What three draft steps past `prompts` each keep, fed the prompts' first tokens."""
        ops = decode_ops(model, variables, 0, 1)
        state, _ = prefill_state(model, variables, ModelInputs(prompts), ops)
        state, hidden, chosen = dataclasses.replace(state, selection={}), state.hidden, []
        for step in range(3):
            state, _, hidden = ops.propose(
                state, hidden.reshape(len(prompts), 1, -1), prompts[:, step:step + 1], None,
                jnp.ones((len(prompts), 1), bool), jnp.full((len(prompts), 1), prompts.shape[1] + step), 0,
                "draft")
            chosen.append(jax.tree.leaves(state.selection))
        return chosen

    error, chosen = jax.jit(checkify.checkify(drafted, errors=checkify.user_checks))(prompts)
    error.throw()
    kept = [[set(row[0, :held].tolist()) for row, held in zip(np.asarray(slots), np.asarray(count)[:, 0],
                                                              strict=True)] for slots, count in chosen]
    for before, after in itertools.pairwise(kept):
        assert all(first < second and len(second - first) == 1
                   for first, second in zip(before, after, strict=True)), kept

    walked = TextGeneration(model, variables, sampling=Sampling(temperature=0.0, pad_token_id=0))
    sharing = dataclasses.replace(walked, sampling=Sampling(
        temperature=0.0, pad_token_id=0, strategy=Speculative(block=4, share_selection=True)))
    requests = [(tuple(prompts[0].tolist()), 20), (tuple(prompts[1, :5].tolist()), 12)]
    assert_drawn_alone(served(Server.from_task(sharing, slots=2, capacity=64), requests), walked, requests)
    # Over a cache no longer than a query's budget, every step reads each key and none chooses.
    wide = model.clone(mixer=mixers.build("qsa_attention", **{**QSA_FIELDS, "indexer_budget": 64}))
    walked, sharing = (dataclasses.replace(task, model=wide) for task in (walked, sharing))
    assert_drawn_alone(served(Server.from_task(sharing, slots=2, capacity=64), requests), walked, requests)
    with pytest.raises(ValueError):
        Speculative(draft_passes=2, share_selection=True)
    whole = decoder(max_seq_len=64, num_nextn_predict_layers=1)
    every = TextGeneration(whole, initialized(whole, jnp.ones((1, 4), jnp.int32)), sampling=sharing.sampling)
    with pytest.raises(ValueError):
        every(prompts, 4, key=0)
