"""A QSA layer's decode over the windows its cache keeps (`dew.nn.qsa.closed_windows`, row 17287): each step
keeps the keys a selection over its whole cache keeps, and a decoder and a server draw through it on par with
their full forwards."""
import contextlib
import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from model_support import allocated_cache, attending, initialized
from reference_error import assert_as_exact, assert_rows_near
from serving_support import (
    Served,
    assert_drawn_alone,
    assert_same_draws,
    assert_served_as_exact,
    assert_served_through_its_cache_as_exact,
    narrowing,
    served,
)
from test_causal_transformer import decoded_against_full, drawn, float64, tiny as decoder

from dew.inference import TextGeneration
from dew.inference.serving_caches import DenseKV, PagedKV
from dew.layout import Forks, coordinates
from dew.nn import programs
from dew.nn.kv_cache import KVCache, write_cache
from dew.nn.qsa import (
    QSA,
    QSAIndexer,
    call_starts,
    closed_windows_compact,
    decode_slots,
    qsa_selection,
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

CALLS = (
    # A prefill of each row's first keys: row 0 one document, row 1 a second document from slot 7, row 2 a
    # short one.
    {0: [(slot, 1) for slot in range(10)], 1: [(slot, 1 + (slot >= 7)) for slot in range(10)],
     2: [(slot, 1) for slot in range(5)]},
    *({0: [(slot, 1)], 1: [(slot, 2)], **({2: [(slot - 5, 1)]} if slot < 14 else {})}
      for slot in range(10, 22)),
    # Row 0 rewound to slot 14, its later keys drawn anew; row 2 taken by a request of two documents over
    # its earlier request's windows, its first prefilled alone.
    {0: [(14, 1)], 1: [(22, 2)], 2: [(slot, 1 + (slot >= 3)) for slot in range(6)]},
    *({0: [(slot - 8, 1)], 1: [(slot, 2)], 2: [(slot - 17, 2)]} for slot in range(23, 40)),
)
"""The writes of each call to a cache of three rows: each row's `(slot, document)` per token, a row absent
from a call taking none (its slots -1)."""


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


def test_a_one_token_rows_packed_run_is_its_token():
    """A row of one token holds one run, its token (`packed_runs`: its offset 0 and length 1, the run past it
    -1), as a packed one-token call's kernels read it, where the run's first token had been formed from the
    row's id changes, none in a row of one."""
    from dew.nn.documents import packed_runs

    offsets, lengths = packed_runs(jnp.asarray([[1], [3]], jnp.int32), 1)
    np.testing.assert_array_equal(np.asarray(offsets), [[0, -1], [0, -1]])
    np.testing.assert_array_equal(np.asarray(lengths), [[1], [1]])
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
    written = window_keys(indexer, window_means(spec, raw.reshape(*closing.shape, ratio, -1)), closing, turn)
    entries = jnp.where(closing >= 0, closing // ratio, -1)
    return (write_cache(blocks, written, entries), write_cache(firsts, closing, entries),
            write_cache(starts, at, slots), at)


def test_a_qsa_decode_step_keeps_the_keys_a_selection_over_its_whole_cache_keeps():
    """A cache's documents' first slots carried call by call (`call_starts`) and its windows written as each
    call's keys close them (`closed_windows`, `cached`), over `CALLS`: a long document, one opening mid-row
    off the windows' parity, a short one, a draw rewound and drawn anew, and a row's later request read over
    its earlier one's windows (none of which a step reads): each written key's start is its document's
    first slot, and each decode step's kept keys (`decode_slots`), in slot order and no more than its budget
    and prefix, are exactly the keys `qsa_selection` keeps over the whole cache's visible keys, its turn of
    each window at its first slot alike."""
    spec, capacity, rows = QSA(2, 16, 4, 2), 48, 3
    indexer = QSAIndexer(spec, dtype=jnp.float32)
    windows = capacity // spec.indexer_compress_ratio
    rng = np.random.default_rng(17287)

    def turn(blocks, first):
        # Any turn of a window by its first slot: one a wrong first slot changes.
        return blocks * (1 + 0.01 * first[..., None]).astype(blocks.dtype)

    def written(module, blocks, firsts, starts, keys, documents, slots):
        return cached(spec, blocks, firsts, starts, keys, documents, slots, turn, module)

    def stepped(module, blocks, firsts, keys, documents, place, start, query):
        start = jnp.where(place >= 0, start, 0)
        kept, count = (each[:, 0] for each in decode_slots(spec, query, blocks, firsts, start[:, None],
                                                            place[:, None], module))
        own = jnp.take_along_axis(documents, jnp.maximum(place, 0)[:, None], axis=1)
        visible = (jnp.arange(capacity)[None] <= place[:, None]) & (documents == own)
        return kept, count, qsa_selection(spec, query, keys, visible[:, None], turn, module)[:, 0]

    variables = indexer.init(jax.random.key(0), jnp.zeros((rows, 1, 8), jnp.float32),
                             method=lambda module, x: module.pooled(module(x)[1]))
    write = jax.jit(lambda *args: indexer.apply(variables, *args, method=written))
    step = jax.jit(lambda *args: indexer.apply(variables, *args, method=stepped))
    blocks, firsts = jnp.zeros((rows, windows, 16), jnp.float32), jnp.full((rows, windows), -1, jnp.int32)
    starts = jnp.zeros((rows, capacity), jnp.int32)
    keys, documents = np.zeros((rows, capacity, 16), np.float32), np.zeros((rows, capacity), np.int32)
    checked = 0
    for call in CALLS:
        width = max(len(tokens) for tokens in call.values())
        slots = np.full((rows, width), -1, np.int32)
        for row, tokens in call.items():
            for column, (slot, document) in enumerate(tokens):
                slots[row, column], documents[row, slot] = slot, document
                keys[row, slot] = rng.normal(size=16)
        blocks, firsts, starts, at = write(blocks, firsts, starts, jnp.asarray(keys), jnp.asarray(documents),
                                           jnp.asarray(slots))
        for row, tokens in call.items():
            for column, (slot, document) in enumerate(tokens):
                opened = slot - np.flatnonzero(documents[row, slot::-1] != document)[:1]
                assert at[row, column] == (opened[0] + 1 if opened.size else 0), (row, slot)
        if width > 1:
            continue
        query = jnp.asarray(rng.normal(size=(rows, 1, 2, 16)), jnp.float32)
        kept, count, selected = step(blocks, firsts, jnp.asarray(keys), jnp.asarray(documents),
                                     jnp.asarray(slots[:, 0]), at[:, 0], query)
        for row in call:
            mine = np.asarray(kept[row, :count[row]])
            assert count[row] <= spec.indexer_budget + spec.indexer_compress_ratio - 1
            assert (np.diff(mine) > 0).all(), mine
            np.testing.assert_array_equal(mine, np.flatnonzero(selected[row]),
                                          err_msg=f"row {row} at {call[row]}")
            checked += 1
    assert checked == 12 * 2 + 4 + 17 * 3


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


def test_a_qsa_pass_past_its_longrope_switch_turns_its_windows_at_its_rows_reach():
    """A QSA decoder under LongRoPE switching its factors at 16 tokens, its uncached pass of 19 tokens on the
    default route (`qsa_bits`: its complete windows of four alone, the last opening at 12, short of the
    switch, its last three queries past it): its windows turn at the factors its queries take, its rows'
    reach (`_phase_reach`), its one row of places (`arange(S)`) read as its rows' are, so the pass is the
    same bits as the pass handed its places for each row, where its windows took their own places' short
    factors beside its queries' long ones."""
    fields = {**QSA_FIELDS, "indexer_budget": 8, "indexer_compress_ratio": 4}
    scaling = LongRopeScaling(short_factor=(1.0,) * 4, long_factor=(2.0, 3.0, 4.0, 5.0),
                              original_max_position_embeddings=16)
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=32, rope_scaling=scaling,
                    dtype="float32")
    ids = jnp.asarray(np.random.default_rng(17287).integers(0, 37, (4, 19)), jnp.int32)
    params = model.init(jax.random.key(0), ids)
    placed = jnp.broadcast_to(jnp.arange(ids.shape[1], dtype=jnp.int32), ids.shape)
    np.testing.assert_array_equal(model.apply(params, ids), model.apply(params, ids, rotary_positions=placed))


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


@pytest.mark.parametrize("budget", [4, 64])
@pytest.mark.parametrize("named", ["reference", None])
def test_a_qsa_decode_step_takes_the_attention_its_caller_names(named, budget):
    """A bf16 QSA decoder of 16-wide heads over 32 slots, windows of two, past its budget of four (its decode
    step reading its kept keys alone, `_kept_read`) or within a budget of 64 (its ordinary cached step, its
    route planned ahead of its launch, `step_route`), the step carrying its row's coordinates as a
    generation's step does, traced for an H100: under `dew.kernels.use(attention="reference")` the step's
    attention the named reference; unnamed, the decode route's kernel (Rime's decode), where the kept keys'
    call took the decode route whatever its caller named, or the mask's own route (XLA's) once the mask was
    gone."""
    from dew import kernels
    from dew.nn.kernels import generation

    fields = {**QSA_FIELDS, "indexer_budget": budget}
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=32, dtype=jnp.bfloat16,
                    num_heads=2)
    ids = jnp.zeros((1, 10), jnp.int32)
    params = model.init(jax.random.key(0), ids[:, :1])
    laid = coordinates(segments=jnp.ones((1, 1), jnp.int32), valid=jnp.ones((1, 1), bool), max_segments=1)

    def prefilled(params, ids):
        cache = allocated_cache(model, params, 1)
        return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])[1]

    def stepped(params, cache, ids):
        return model.apply({**params, **cache}, ids, decode=True, coordinates=laid, mutable=["cache"])[0]

    with contextlib.ExitStack() as stack:
        stack.enter_context(generation.assumed("sm90"))
        if named:
            stack.enter_context(kernels.use(attention=named))
        held = jax.eval_shape(prefilled, params, ids[:, :9])
        routes = stack.enter_context(generation.routes())
        jax.eval_shape(stepped, params, held, ids[:, 9:])
    taken = {route.kernel for route in routes if route.choice in ("attention", "decode")}
    assert taken, [(route.choice, route.kernel) for route in routes]
    # Named, the reference alone; unnamed, a kernel of the decode route, not the mask's XLA nor the reference.
    assert (taken == {named}) if named else not taken & {"xla", "reference"}, [
        (route.choice, route.kernel) for route in routes]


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


@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=64, pages=16), "chunk": 5}],
                         ids=["dense", "paged-in-pieces"])
def test_a_qsa_servers_admitting_steps_read_their_rows_to_their_reach(options):
    """A server of QSA rows of twice the least reach a step reads (`SHARED_PAGES_FROM`), prepared for its
    prompts (`Server.prepare`), admits them in steps that read that many slots of each row once those have
    compiled (`Dense.reach`; row 19417: a prompt's every piece copied its row's whole capacity of keys), and
    each request draws what it draws alone."""
    from dew.inference.serving import Server
    from dew.inference.serving_caches import SHARED_PAGES_FROM

    capacity = 2 * SHARED_PAGES_FROM
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity)
    lone = TextGeneration(model, initialized(model), sampling=Sampling(temperature=0.0))
    requests = [(np.arange(length, dtype=np.int32) % 7 + 1, budget)
                for length, budget in ((12, 20), (5, 9), (22, 30))]
    server = narrowing(Server.from_task(lone, slots=2, capacity=capacity, admission=1,
                                        **({"cache": DenseKV()} | options)))
    server.prepare([prompt for prompt, _ in requests])
    for _ in range(2):
        server.programs.drained()
        server.programs.calls.clear()
        tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
        server.run()
    admitted = {call.placement.reach for call in server.programs.calls.values() if call.admission is not None}
    assert admitted == {SHARED_PAGES_FROM}, admitted
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt[None], budget, key=key))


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
        """The times a full pass runs an indexer."""
        ran = []

        def counting(call, args, kwargs, context):
            if isinstance(context.module, QSAIndexer) and context.method_name == "__call__":
                ran.append(context.module.path)
            return call(*args, **kwargs)

        with nn.intercept_methods(counting):
            jax.eval_shape(looped(loop).apply, params, tokens)
        return len(ran)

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


def test_a_qsa_cache_keeps_window_state_only_where_its_rows_merge_into_a_cache_discarding_windows():
    """A QSA decoder whose budget covers its cache (64 slots, windows of four, a budget of 64: every query
    sees every window) keeps its indexer's keys and places alone, no window keys, first slots or document
    starts its steps would write and never read; so does the same decoder over 1024 slots sized to 64 for a
    request of its own (`cache_sized`, a generation's bucket), which no other cache's rows take; narrowed
    to 64 for rows merging into its 1024-slot cache (`merge_sized`, a server's prompt bucket) it keeps that
    cache's window state, which its rows carry there; and no record of the narrowed decoder names the cache
    it merges into."""
    from dew.inference.tasks import cache_sized, merge_sized
    from dew.nn.kv_cache import INDEX_FIRSTS, INDEX_STARTS, INDEX_WINDOWS
    from dew.registry import ModelConfig

    fields = {**QSA_FIELDS, "indexer_budget": 64, "indexer_compress_ratio": 4}

    def kept(model) -> set[str]:
        params = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, 1), jnp.int32))
        cache = jax.eval_shape(lambda p: allocated_cache(model, p, 1), params)
        return set(cache["layers_0"]["self_attn"])

    windowed = {INDEX_WINDOWS, INDEX_FIRSTS, INDEX_STARTS}
    covered = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=64)
    wide = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=1024)
    assert not windowed & kept(covered), kept(covered)
    own = cache_sized(wide, 64)
    assert not windowed & kept(own), kept(own)
    merging = merge_sized(wide, 64)
    assert windowed <= kept(merging), kept(merging)
    assert ModelConfig.from_model(merging) == ModelConfig.from_model(own)


def test_a_decoder_sizing_its_cache_by_capacity_alone_is_sized_for_a_request_and_for_a_merge():
    """Row 17618: a decoder plugin stating `CacheCapacity` as it stands, `with_cache_capacity(self, capacity)`
    alone, is sized for a request of its own (`cache_sized`) and for a server's prompt bucket merging into
    its cache (`merge_sized`, `serving_kernel.rows_prefilled`), its own resize either way: where the merge
    rode the capacity call as a keyword, which such a decoder takes none of (a TypeError)."""
    from dew.inference import tasks

    class Plugin(nn.Module):
        max_seq_len: int

        @nn.nowrap
        def with_cache_capacity(self, capacity: int) -> "Plugin":
            return self.clone(max_seq_len=capacity)

    wide = Plugin(1024)
    for sized in (tasks.cache_sized(wide, 64), tasks.merge_sized(wide, 64)):
        assert isinstance(sized, Plugin) and sized.max_seq_len == 64, sized


def test_a_narrow_qsa_cache_holding_no_window_steps_alike_observed_or_not():
    """A QSA decoder over 1024 slots, windows of 128 and a budget of 512 (its cache discards windows),
    narrowed to 64 slots for rows merging into its cache (`with_merged_capacity`: a
    prompt bucket holding no whole window, its window state its resident cache's): a cached step reads its
    keys densely, its caller capturing the indexer's norm or not, the same bits either way, where the
    observed step scored its cache's windows, none, and refused to trace."""
    fields = {**QSA_FIELDS, "indexer_budget": 512, "indexer_compress_ratio": 128}
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=1024).with_merged_capacity(64)
    tokens = jnp.asarray(np.random.default_rng(17522).integers(0, 37, (1, 4)), jnp.int32)
    params = model.init(jax.random.key(0), tokens[:, :1])

    def step(observed: bool):
        cache = allocated_cache(model, params, 1)
        _, held = model.apply({**params, "cache": cache}, tokens[:, :3], decode=True, mutable=["cache"])
        out, _ = model.apply({**params, "cache": held["cache"]}, tokens[:, 3:4], decode=True,
                             mutable=["cache", "intermediates"] if observed else ["cache"],
                             capture_intermediates=observed and (
                                 lambda module, _: module.name == "k_layernorm"))
        return out

    np.testing.assert_array_equal(step(observed=True), step(observed=False))


@pytest.mark.parametrize("reach", [None, 40], ids=["whole", "reaching"])
@pytest.mark.parametrize("queries", [1, 4])
def test_a_qsa_decode_step_reads_no_product_and_runs_no_scan_over_its_caches_capacity(queries, reach):
    """A QSA decoder's cached step over 96 slots (48 windows, of which a query keeps two and its prefix), or
    its cached call of four queries (a speculative block's verify, row 17377), the work its outputs read
    (dead code dropped): its indexer scores the cache's windows and its attention each query's five kept
    keys, so no product reads the cache's 96 keys (where its selection scored every slot and its attention
    read them all through a `[B, S, 96]` mask), and its documents' first slots are carried by the slots it
    writes and its document continues the slot's before it, so no running scan, sort, top-k or reduction
    reads them (where each step ran a running maximum over the cache's documents, and a maximum over its
    row's), and its windows wait normed and turned (`window_keys`), so no root or rotary angle is taken over
    the 48 (where each step normed and turned every window again), and a dense row's windows are its own, so
    no division of their first slots checks whose they are (a paged pool's reader's check,
    `_windows_read`). A step whose rows hold at most 40 slots (`kv_cache.reaching`, a server's decoding
    step at its rows' reach) scores those slots' 20 windows alone, no product over the cache's 48."""
    from jax._src.interpreters import partial_eval

    from dew.nn.kv_cache import reaching

    capacity = 96
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity)
    ids = jnp.zeros((2, queries), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids[:, :1])
    cache = jax.eval_shape(lambda p: allocated_cache(model, p, 2), params)

    def step(params, cache, ids):
        with reaching(reach):
            return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    traced = jax.make_jaxpr(step)(params, cache, ids)
    live, _ = partial_eval.dce_jaxpr(traced.jaxpr, used_outputs=True, instantiate=True)
    read = [(eq.primitive.name, tuple(var.aval.shape)) for eq in programs.equations(live)
            for var in eq.invars if isinstance(var.aval, ShapedArray)]
    products = [shape for name, shape in read if name == "dot_general"]
    scans = [(name, shape) for name, shape in read if capacity in shape and name in SCANS]
    windows = capacity // QSA_FIELDS["indexer_compress_ratio"]
    rebuilt = [(name, shape) for name, shape in read if name in ("rsqrt", "cos", "sin") and windows in shape]
    owned = [(name, shape) for name, shape in read if name == "div" and shape == (2, windows)]
    assert products and not [shape for shape in products if capacity in shape], products
    budget = QSA_FIELDS["indexer_budget"] + QSA_FIELDS["indexer_compress_ratio"] - 1
    assert [shape for shape in products if budget in shape], products
    scored = (capacity if reach is None else reach) // QSA_FIELDS["indexer_compress_ratio"]

    def over(count: int) -> list[tuple[int, ...]]:
        # A product over `count` slots or windows of the step's rows, which lead its operand (a weight's
        # axes may hold the same number).
        return [shape for shape in products if shape[0] == ids.shape[0] and count in shape[1:]]
    assert over(scored), products
    assert reach is None or not over(windows), products
    assert not scans, scans
    assert not rebuilt, rebuilt
    assert not owned, owned


def test_a_qsa_cached_call_hiding_a_key_reads_its_kept_keys_and_no_query_by_slot_table():
    """Row 17613: a QSA decoder's cached call of three queries over 96 slots (a speculative block's verify),
    hiding a key (`attention_key_valid`), the work its outputs read (dead code dropped): its attention each
    query's kept keys, its windows those of the keys it sees (`_seen`), so no product reads the cache's 96
    keys (a `[B, S, 96]` mask's dense selection), and its visible keys' ranks formed once a row, so no table
    of its queries by its slots is formed (where its gather repeated the row's slots for each query); three,
    so no other axis of the cache's (its scales' four) reads as its queries'."""
    from jax._src.interpreters import partial_eval

    capacity, queries = 96, 3
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity)
    ids = jnp.zeros((2, queries), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids[:, :1])
    cache = jax.eval_shape(lambda p: allocated_cache(model, p, 2), params)
    valid = jnp.ones((2, capacity), bool).at[:, 2].set(False)

    def step(params, cache, ids):
        return model.apply({**params, "cache": cache}, ids, decode=True, attention_key_valid=valid,
                           mutable=["cache"])

    traced = jax.make_jaxpr(step)(params, cache, ids)
    live, _ = partial_eval.dce_jaxpr(traced.jaxpr, used_outputs=True, instantiate=True)
    shapes = [(eq.primitive.name, tuple(var.aval.shape)) for eq in programs.equations(live)
              for var in (*eq.invars, *eq.outvars) if isinstance(var.aval, ShapedArray)]
    products = [shape for name, shape in shapes if name == "dot_general"]
    assert products and not [shape for shape in products if capacity in shape], products
    tables = [(name, shape) for name, shape in shapes if capacity in shape
              and {queries, 2 * queries} & set(shape[:shape.index(capacity)])]
    assert not tables, tables


def test_a_qsa_cached_call_past_its_rows_slots_scores_the_windows_its_cache_keeps():
    """A QSA decoder's cached call of 24 queries over 96 slots (48 windows), its kept keys (24 queries of
    five) past a row's slots: its selections packed as bits over the row's keys (`_bits_kept`: `piece_bits`),
    the cache's windows scored as it keeps them, normed and turned for the twelve its call closes alone, so
    no root or rotary angle is taken over the cache's slots or windows (where it pooled the cache's raw keys
    into a block for each of its 96 slots, normed and turned each)."""
    from jax._src.interpreters import partial_eval

    capacity, windows = 96, 96 // QSA_FIELDS["indexer_compress_ratio"]
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity)
    ids = jnp.zeros((2, 24), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids[:, :1])
    cache = jax.eval_shape(lambda p: allocated_cache(model, p, 2), params)

    def call(params, cache, ids):
        return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    traced = jax.make_jaxpr(call)(params, cache, ids)
    live, _ = partial_eval.dce_jaxpr(traced.jaxpr, used_outputs=True, instantiate=True)
    rebuilt = [(eq.primitive.name, tuple(var.aval.shape)) for eq in programs.equations(live)
               for var in eq.invars if isinstance(var.aval, ShapedArray)
               and eq.primitive.name in ("rsqrt", "cos", "sin")
               and {capacity, windows} & set(var.aval.shape)]
    assert not rebuilt, rebuilt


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


def test_a_cached_qsa_prefill_pools_the_windows_it_closes_alone():
    """A QSA decoder's cached prefill of 12 tokens over 96 slots, windows of two: its window writes gather the
    raw keys of the six windows it closes, 12 rows a row (`closed_windows_compact`), where they gathered a
    window for every key it writes (24)."""
    capacity, length = 96, 12
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity)
    ids = jnp.zeros((2, length), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids[:, :1])
    cache = jax.eval_shape(lambda p: allocated_cache(model, p, 2), params)

    def prefill(params, cache, ids):
        return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    traced = jax.make_jaxpr(prefill)(params, cache, ids)
    raw = (2, capacity, QSA_FIELDS["indexer_head_dim"])
    pooled = [out.shape[1] for eq in programs.equations(traced.jaxpr)
              if eq.primitive.name == "gather" and isinstance(source := eq.invars[0].aval, ShapedArray)
              and isinstance(out := eq.outvars[0].aval, ShapedArray) and tuple(source.shape) == raw]
    assert pooled and max(pooled) == length, pooled


SCANS = {"cumsum", "cummax", "cummin", "cumprod", "cumlogsumexp", "sort", "top_k", "argmax", "argmin",
         "reduce_max", "reduce_min", "reduce_sum", "reduce_or", "reduce_and"}
"""The passes a selection over a cache's capacity ran beside its products: running scans, sorts, top-k and
reductions."""


def _negated(next_fun, args, kwargs, context):
    """An interceptor (`nn.intercept_methods`) negating what the indexer's key norm returns, which reranks
    the windows (a scale would rank them alike)."""
    out = next_fun(*args, **kwargs)
    return -out if context.module.name == "k_layernorm" and context.method_name == "__call__" else out


def _negated_weight(next_fun, args, kwargs, context):
    """An interceptor (`nn.intercept_methods`) negating the indexer's key norm's stored gain `1 + w` (its
    `weight` method's `w`, read as `-2 - w`), which reranks the windows as `_negated` does."""
    out = next_fun(*args, **kwargs)
    return -2 - out if context.module.name == "k_layernorm" and context.method_name == "weight" else out


@pytest.mark.parametrize("caller", ["observed", "intercepted", "intercepted weight"])
def test_a_qsa_decode_step_whose_caller_reads_or_replaces_its_norm_leaves_its_cache_as_a_plain_step(caller):
    """A decoder of one QSA layer (its cache what its inputs write, none of its outputs), its cached steps'
    caller capturing its indexer's norm (`capture_intermediates`) or replacing what it returns or the weight
    it reads (`nn.intercept_methods`, negated): an observed step normalizes the cache's windows once, from
    their raw keys (`[2, 16, 16]`), and no window its key closes (`[2, 1, 16]`); a replaced one ranks them
    by the replaced norm alone. Either way the cache keeps its windows as the norm's arithmetic forms them
    of its stored weight (`QSAIndexer.canonical`), which no observed or replaced method of the norm reaches,
    so a step after them, no longer observed or replaced, computes what a step of a run never observed or
    replaced does, bit for bit."""
    capacity = 32
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity, dtype="float32",
                    num_layers=1)
    tokens = jnp.asarray(np.random.default_rng(17287).integers(0, 37, (2, 14)), jnp.int32)
    params = model.init(jax.random.key(0), tokens[:, :8])

    def run(watched: bool):
        cache = allocated_cache(model, params, 2)
        captured, outputs = [], []
        for begin, end in ((0, 9), (9, 10), (10, 11), (11, 12)):
            observed = watched and begin > 0 and caller == "observed"
            replaced = watched and begin > 0 and caller.startswith("intercepted")
            interceptor = _negated_weight if caller == "intercepted weight" else _negated
            with nn.intercept_methods(interceptor) if replaced else contextlib.nullcontext():
                out, held = model.apply({**params, "cache": cache}, tokens[:, begin:end], decode=True,
                                        mutable=["cache", "intermediates"] if observed else ["cache"],
                                        capture_intermediates=observed and (
                                            lambda module, _: module.name == "k_layernorm"))
            cache = held["cache"]
            captured.append(jax.tree.leaves(held.get("intermediates", {})))
            outputs.append(out)
        last, _ = model.apply({**params, "cache": cache}, tokens[:, 12:13], decode=True, mutable=["cache"])
        return captured, outputs, last

    captured, outputs, last = run(watched=True)
    _, plain_outputs, plain = run(watched=False)
    if caller == "observed":
        # Each observed step's normed windows the cache's, none of a window its key closes.
        windows = [{leaf.shape for leaf in leaves if leaf.ndim == 3} for leaves in captured[1:]]
        assert windows == [{(2, capacity // QSA_FIELDS["indexer_compress_ratio"], 16)}] * 3, windows
    else:
        # The replaced norm ranks a replaced step's windows: some step reads other keys than a plain one.
        assert any(np.any(np.asarray(ours) != np.asarray(theirs))
                   for ours, theirs in zip(outputs[1:], plain_outputs[1:], strict=True))
    np.testing.assert_array_equal(last, plain)


@pytest.mark.parametrize("hidden", [False, True], ids=["every-key", "a-key-hidden"])
@pytest.mark.parametrize("cached", [True, False], ids=["cached", "uncached"])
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


@COMPILES_ON_CPU
def test_a_qsa_selection_walks_each_shards_own_rows_back_along_their_keys():
    """QSA's selection over the keys each query sees (`qsa_selection`, a cached call's over forks or a call
    observing its indexer's norm) of four rows an Explicit fsdp axis splits, lowered for B300s: its walk back
    along each key's previous visible key (`_closed_blocks`: its gathers, and the loop carrying each block's
    member, whose type its placement is) runs on each device's own rows (`row_shards`), each row's alone."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus

    spec, rows, queries, keys = QSA(2, 16, 8, 2), 4, 8, 64
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)

    def select(module, query, raw, visible):
        return qsa_selection(spec, query, raw, visible, lambda blocks, first: blocks, module)

    variables = jax.eval_shape(lambda: indexer.init(jax.random.key(0), jnp.zeros((1, 1, 8), jnp.bfloat16),
                                                    method=lambda module, x: module.pooled(module(x)[1])))
    shapes = (((rows, queries, 2, 16), jnp.bfloat16), ((rows, keys, 16), jnp.bfloat16),
              ((rows, queries, keys), jnp.bool_))
    mesh = Mesh(np.array(compile_only_gpus("sm103", count=4)), ("fsdp",), axis_types=(AxisType.Explicit,))
    with nn.logical_axis_rules(DEFAULT_RULES), compiling_for("sm103", mesh), jax.set_mesh(mesh):
        placed, whole = NamedSharding(mesh, PartitionSpec("fsdp")), NamedSharding(mesh, PartitionSpec())
        weights = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=whole),
                               variables)
        traced = jax.jit(lambda held, *args: indexer.apply(held, *args, method=select)).trace(weights, *(
            jax.ShapeDtypeStruct(shape, dtype, sharding=placed) for shape, dtype in shapes))
        traced.lower()
    walks = [eq for eq in programs.equations(traced.jaxpr.jaxpr) if eq.primitive.name == "shard_map"
             and any(inner.primitive.name == "cummax" for inner in programs.equations(eq.params["jaxpr"]))]
    assert walks and all(eq.params["in_specs"][0][0] == "fsdp" for eq in walks), walks


@pytest.mark.parametrize("field", ["pairwise_mask", "key_runs"])
def test_a_qsa_layer_called_alone_refuses_a_calls_pairwise_mask_or_key_runs(field):
    """Row 17778: a QSA layer as its mixer builds it, called alone (not through its decoder block, which
    refuses a field its layer reads not), refuses a call's pairwise mask or key runs, which may hide a key
    from one query that sees the keys after it from another (`QSA_UNREAD`), where it ran a pairwise mask as
    its keys' validity within its documents and read none of the keys it named in another."""
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.mixers import MixerContext

    context = MixerContext(emb_features=32, num_heads=2, num_kv_heads=1, head_dim=16, max_seq_len=16)
    layer = mixers.build("qsa_attention", **QSA_FIELDS).build(context)()
    x = jax.random.normal(jax.random.key(17778), (1, 4, 32))
    variables = layer.init(jax.random.key(0), x)
    stated = {"pairwise_mask": jnp.ones((1, 4, 4), bool), "key_runs": jnp.zeros((1, 4, 1, 2), jnp.int32)}
    with pytest.raises(ValueError):
        layer.apply(variables, x, MixerCall(AttentionMetadata(**{field: stated[field]})))


def test_an_observed_forked_qsa_prefill_leaves_the_windows_its_documents_close():
    """A QSA decoder keeping one window of four, prefilled with two tokens, then a cached call over forks
    (`dew.batch.Forks`): a root token at slot 2 continuing the row's document and a child of four tokens over
    it at slots 3 to 6, whose queries see the prefix and the root; its caller capturing the indexer's norm
    or not. The cache keeps the window the child's keys close (slots 3 to 6, its own document's), whatever
    the call's selection pooled over what its queries see, so the plain step at slot 7 after it computes the
    same bits either way."""
    capacity = 32
    fields = {**QSA_FIELDS, "indexer_compress_ratio": 4}
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=capacity, dtype="float32")
    tokens = jnp.asarray(np.random.default_rng(17287).integers(0, 37, (1, 8)), jnp.int32)
    params = model.init(jax.random.key(0), tokens)
    segments = jnp.asarray([[1, 2, 2, 2, 2]], jnp.int32)
    parents = np.asarray([[0, 1]], np.int32)
    forks = Forks(jnp.asarray(parents), depth=Forks.depth_of(parents), held=Forks.held_of(parents))
    valid = segments > 0
    laid = dataclasses.replace(coordinates(
        segments=segments, valid=valid, max_segments=2,
        positions=forks.positions(segments, jnp.asarray([2], jnp.int32), valid)), forks=forks)

    def run(observed: bool):
        cache = allocated_cache(model, params, 1)
        _, held = model.apply({**params, "cache": cache}, tokens[:, :2], decode=True, mutable=["cache"])
        _, held = model.apply({**params, "cache": held["cache"]}, tokens[:, 2:7], decode=True,
                              coordinates=laid, mutable=["cache", "intermediates"] if observed else ["cache"],
                              capture_intermediates=observed and (
                                  lambda module, _: module.name == "k_layernorm"))
        step, _ = model.apply({**params, "cache": held["cache"]}, tokens[:, 7:8], decode=True,
                              mutable=["cache"])
        return step

    np.testing.assert_array_equal(run(observed=True), run(observed=False))


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm90", "sm100"])
def test_a_qsa_decode_step_splits_its_kept_keys_over_flashdecodes_walk_on_a_gpu(target):
    """A bf16 QSA decoder's cached step over 4096 slots, heads 128 wide, its query keeping 64 of 1024 windows
    of four and its prefix (259 keys), lowered for an H100 and a B200: its indexer scores the cache's 1024
    windows, its top-k mask chooses among them, and its attention is Rime's split decode
    (`attention_decode_split_kv`, then its merge) over the keys it gathered, so no launch reads the cache's
    4096 slots (row 17287: its selection scored every slot and its attention read them all). Its indexer
    reads the windows where the cache keeps them: a dense cache's rows of them, or a paged one's pool through
    its rows' tables, none gathered (row 19335). Over pages its attention reads its kept keys from the pool
    too, its 128 pages of 64 slots as 8192 of one through its own slots' table, and copies none out."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    capacity, fields = 4096, {"indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 256,
                              "indexer_compress_ratio": 4}
    ids = jnp.zeros((2, 1), jnp.int32)
    windows = {KVCache(): [(2, 1024, 128)], KVCache(page_size=64): [(128, 16, 128), (2, 64)]}
    for layout, kept in windows.items():
        model = decoder(mixer=mixers.build("qsa_attention", **fields), emb_features=512, num_heads=4,
                        num_layers=1, max_seq_len=capacity, dtype="bfloat16", kv_cache=layout)
        params = jax.eval_shape(model.init, jax.random.key(0), ids)
        cache = jax.eval_shape(functools.partial(allocated_cache, model, rows=2), params)

        def step(params, cache, ids, model=model):
            return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

        calls = kernel_calls(lowered_for(jax.jit(step), (params, cache, ids), target))
        names = [call.name for call in calls]
        split = [call.signature[0][1][0] for call in calls if call.name == "attention_decode_split_kv"]
        read = [shape for call in calls for shape, _ in call.signature[0] if capacity in shape]
        assert "top_k_mask" in names and not read, (names, read)
        if layout.page_size is None:
            assert split and all(259 <= keys[1] < capacity for keys in split), (names, split)
        else:
            operands = [[shape for shape, _ in call.signature[0]] for call in calls
                        if call.name in ("attention_decode_direct", "attention_decode_split_kv")]
            pools = [[shape for shape in shapes if 8192 in shape and shape[-1] == 128] for shapes in operands]
            assert operands and all(len(pool) == 2 for pool in pools), operands
            tables = [[shape for shape in shapes if len(shape) == 2] for shapes in operands]
            assert all(any(rows == 2 and 259 <= keys < capacity for rows, keys in held)
                       for held in tables), tables
        (scored_call,) = [call for call in calls if call.name == "indexer_scores"]
        scored = [shape for shape, _ in scored_call.signature[0]]
        assert scored == [(2, 1, 4, 128), *kept, (2,)], scored
        scored_out = [shape for shape, _ in scored_call.signature[1]]
        assert scored_out == [(2, 1, 1024)], scored_out


@COMPILES_ON_CPU
@pytest.mark.parametrize("queries", [1, 4])
def test_a_qsa_decode_steps_window_writes_and_kept_keys_each_read_a_shards_own_rows(queries):
    """A decode step's (or a cached call's of four queries, a speculative block's) window writes (`cached`)
    and kept keys (`decode_slots`) over four rows an Explicit fsdp axis splits beside two Auto data replicas,
    lowered for B300s: each of their maps over rows (`rows_mapped`, the top-k mask's own) places its rows on
    both axes, each device's own row's queries alone, so no device computes a row its data replica holds as
    well."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus

    spec, capacity, rows = QSA(2, 16, 8, 2), 64, 4
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)
    windows = capacity // spec.indexer_compress_ratio

    def turn(blocks, first):
        return blocks

    def step(module, blocks, firsts, starts, keys, documents, slots, query):
        blocks, firsts, _, at = cached(spec, blocks, firsts, starts, keys, documents, slots, turn, module)
        return decode_slots(spec, query, blocks, firsts, at, slots, module)

    variables = jax.eval_shape(lambda: indexer.init(jax.random.key(0), jnp.zeros((1, 1, 8), jnp.bfloat16),
                                                    method=lambda module, x: module.pooled(module(x)[1])))
    shapes = (((rows, windows, 16), jnp.bfloat16), ((rows, windows), jnp.int32),
              ((rows, capacity), jnp.int32), ((rows, capacity, 16), jnp.bfloat16),
              ((rows, capacity), jnp.int32), ((rows, queries), jnp.int32),
              ((rows, queries, 2, 16), jnp.bfloat16))
    devices = np.array(compile_only_gpus("sm103", count=4)).reshape(2, 2)
    mixed = Mesh(devices, ("data", "fsdp"), axis_types=(AxisType.Auto, AxisType.Explicit))
    with nn.logical_axis_rules(DEFAULT_RULES), compiling_for("sm103", mixed), jax.set_mesh(mixed):
        placed, whole = NamedSharding(mixed, PartitionSpec("fsdp")), NamedSharding(mixed, PartitionSpec())
        weights = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=whole),
                               variables)
        traced = jax.jit(lambda held, *args: indexer.apply(held, *args, method=step)).trace(weights, *(
            jax.ShapeDtypeStruct(shape, dtype, sharding=placed) for shape, dtype in shapes))
        traced.lower()
    maps = [(eq.params["in_specs"][0][0], eq.params["jaxpr"].invars[0].aval.shape[0])
            for eq in programs.equations(traced.jaxpr.jaxpr) if eq.primitive.name == "shard_map"]
    assert maps and all(spec == ("data", "fsdp") and held in (1, queries) for spec, held in maps), maps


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
