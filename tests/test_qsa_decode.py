"""A QSA layer's decode over the windows its cache keeps (`dew.nn.qsa.cached_windows`, row 17287): each step
keeps the keys a selection over its whole cache keeps, and a decoder and a server draw through it on par with
their full forwards."""
import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from model_support import allocated_cache, attending, initialized
from serving_support import Served, assert_served_as_exact
from test_causal_transformer import decoded_against_full, tiny as decoder

from dew.inference import TextGeneration
from dew.layout import Forks, coordinates
from dew.nn import programs
from dew.nn.qsa import QSA, QSAIndexer, cached_windows, call_starts, decode_slots, qsa_selection
from dew.nn.rope import LongRopeScaling
from dew.registry import mixers

QSA_FIELDS = {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4, "indexer_compress_ratio": 2}
"""A layer keeping two windows of two keys and its unfinished prefix: it discards a document's keys from six
on."""

SEEDS = {"qsa cached decode": 16, "qsa cached decode, projected sinks": 16,
         "qsa cached decode, longrope past its switch": 16, "served qsa": 16,
         "served qsa, prompts within its budget": 16}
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


def test_a_qsa_decode_step_keeps_the_keys_a_selection_over_its_whole_cache_keeps():
    """A cache's documents' first slots carried call by call (`call_starts`) and its windows written as each
    call's keys close them (`cached_windows`), over `CALLS`: a long document, one opening mid-row off the
    windows' parity, a short one, a draw rewound and drawn anew, and a row's later request read over its
    earlier one's windows (none of which a step reads): each written key's start is its document's first
    slot, and each decode step's kept keys (`decode_slots`), in slot order and no more than its budget and
    prefix, are exactly the keys `qsa_selection` keeps over the whole cache's visible keys, its turn of
    each window at its first slot alike."""
    spec, capacity, rows = QSA(2, 16, 4, 2), 48, 3
    indexer = QSAIndexer(spec, dtype=jnp.float32)
    windows = capacity // spec.indexer_compress_ratio
    rng = np.random.default_rng(17287)

    def turn(blocks, first):
        # Any turn of a window by its first slot: one a wrong first slot changes.
        return blocks * (1 + 0.01 * first[..., None]).astype(blocks.dtype)

    def written(module, blocks, firsts, starts, keys, documents, slots):
        at = call_starts(documents, slots, starts)
        starts = starts.at[jnp.arange(rows)[:, None], jnp.where(slots >= 0, slots, capacity)].set(
            at, mode='drop')
        return *cached_windows(spec, blocks, firsts, keys, slots, at, turn, module), starts, at

    def stepped(module, blocks, firsts, keys, documents, place, start, query):
        start = jnp.where(place >= 0, start, 0)
        kept, count = decode_slots(spec, query, blocks, firsts, start, place, module)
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
                                   "qsa cached decode, longrope past its switch"])
def test_a_qsa_decoder_decodes_on_par_with_its_full_passes(label):
    """A decoder of QSA layers over a cache of 32 slots, prefilled with three tokens and stepped through
    thirteen more, its steps reading only the keys they keep (`_gathered`), with sinks its queries project
    or none, or under LongRoPE switching its factors at 16 tokens, prefilled with 17 (each window its prompt
    closes turned at the factors its prompt's keys take, the long ones, as a full pass turns them, where
    the windows' own places took the short ones) and stepped to 24: on par with its full passes at each
    width (check 1, `decoded_against_full`), each discarding a window from six keys on."""
    longrope = "longrope" in label
    scaling = (LongRopeScaling(short_factor=(1.0,) * 4, long_factor=(2.0, 3.0, 4.0, 5.0),
                               original_max_position_embeddings=16) if longrope else None)
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS, projected_sinks="sinks" in label),
                    max_seq_len=32, rope_scaling=scaling)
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
@pytest.mark.parametrize("label", ["served qsa", "served qsa, prompts within its budget"])
def test_a_server_of_qsa_layers_admits_narrow_prefills_into_its_rows_and_draws_as_a_full_forward(label):
    """A server of four rows over a QSA decoder, its prompts prefilled in a forward of their own (QSA takes no
    mixed step) narrower than its rows, its rows' windows kept in its cache as their prompts and draws close
    them; or its prompts within a budget of 64 keys (16 windows of four), prefilled over a cache at their
    bucket's width of 64 whose queries see all its windows, which carries the windows they close into the
    resident cache of 128 slots their rows draw past the budget in (`_indexed`, where the narrow cache kept
    no windows and its rows' merge refused): every request draws what it draws alone, its likelihoods on par
    with a full forward (check 1, `assert_served_as_exact`)."""
    within = "within" in label
    fields = ({**QSA_FIELDS, "indexer_budget": 64, "indexer_compress_ratio": 4} if within else QSA_FIELDS)
    capacity = 128 if within else 64
    model = decoder(mixer=mixers.build("qsa_attention", **fields), max_seq_len=capacity)
    task = TextGeneration(model, initialized(model))
    requests = (Served(40), Served(33)) if within else (Served(7), Served(5), Served(9))
    assert_served_as_exact(task, requests, label, serving={"slots": 4, "capacity": capacity},
                           seeds=(SEEDS[label],) * 2, budget=30 if within else 8)


def test_a_qsa_cache_keeps_window_state_only_where_its_rows_merge_into_a_cache_discarding_windows():
    """A QSA decoder whose budget covers its cache (64 slots, windows of four, a budget of 64: every query
    sees every window) keeps its indexer's keys and places alone, no window keys, first slots or document
    starts its steps would write and never read; so does the same decoder over 1024 slots sized to 64 for a
    request of its own (`cache_sized`, a generation's bucket), which no other cache's rows take; narrowed
    to 64 for rows merging into its 1024-slot cache (`merge_sized`, a server's prompt bucket) it keeps that
    cache's window state, which its rows carry there; and no record of the narrowed decoder names the cache
    it merges into."""
    from dew.inference.tasks import cache_sized, merge_sized
    from dew.nn.mixers.attention import INDEX_FIRSTS, INDEX_STARTS, INDEX_WINDOWS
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


def test_a_qsa_decode_step_reads_no_product_and_runs_no_scan_over_its_caches_capacity():
    """A QSA decoder's cached step over 96 slots (48 windows, of which a query keeps two and its prefix), the
    work its outputs read (dead code dropped): its indexer scores the cache's windows and its attention the
    five keys it keeps, so no product reads the cache's 96 keys (where its selection scored every slot and
    its attention read them all), and its documents' first slots are carried by the slots it writes and
    its document continues the slot's before it, so no running scan, sort, top-k or reduction reads them
    (where each step ran a running maximum over the cache's documents, and a maximum over its row's), and
    its windows wait normed and turned (`cached_windows`), so no root or rotary angle is taken over the 48
    (where each step normed and turned every window again)."""
    from jax._src.interpreters import partial_eval

    capacity = 96
    model = decoder(mixer=mixers.build("qsa_attention", **QSA_FIELDS), max_seq_len=capacity)
    ids = jnp.zeros((2, 1), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids)
    cache = jax.eval_shape(lambda p: allocated_cache(model, p, 2), params)

    def step(params, cache, ids):
        return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    traced = jax.make_jaxpr(step)(params, cache, ids)
    live, _ = partial_eval.dce_jaxpr(traced.jaxpr, used_outputs=True, instantiate=True)
    read = [(eq.primitive.name, tuple(var.aval.shape)) for eq in programs.equations(live)
            for var in eq.invars if isinstance(var.aval, ShapedArray)]
    products = [shape for name, shape in read if name == "dot_general"]
    scans = [(name, shape) for name, shape in read if capacity in shape and name in SCANS]
    windows = capacity // QSA_FIELDS["indexer_compress_ratio"]
    rebuilt = [(name, shape) for name, shape in read if name in ("rsqrt", "cos", "sin") and windows in shape]
    assert products and not [shape for shape in products if capacity in shape], products
    budget = QSA_FIELDS["indexer_budget"] + QSA_FIELDS["indexer_compress_ratio"] - 1
    assert [shape for shape in products if budget in shape], products
    assert not scans, scans
    assert not rebuilt, rebuilt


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
    windows, its top-k mask chooses among them, and its attention is the template's split decode
    (`attention_forward_split`, then its merge) over the keys it gathered, so no launch reads the cache's
    4096 slots (row 17287: its selection scored every slot and its attention read them all)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    capacity, fields = 4096, {"indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 256,
                              "indexer_compress_ratio": 4}
    model = decoder(mixer=mixers.build("qsa_attention", **fields), emb_features=512, num_heads=4,
                    num_layers=1, max_seq_len=capacity, dtype="bfloat16")
    ids = jnp.zeros((2, 1), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids)
    cache = jax.eval_shape(lambda p: allocated_cache(model, p, 2), params)

    def step(params, cache, ids):
        return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    calls = kernel_calls(lowered_for(jax.jit(step), (params, cache, ids), target))
    names = [call.name for call in calls]
    split = [call.signature[0][1][0] for call in calls if call.name == "attention_forward_split"]
    read = [shape for call in calls for shape, _ in call.signature[0] if capacity in shape]
    assert "top_k_mask" in names and split and all(259 <= keys[1] < capacity for keys in split), (names,
                                                                                                  split)
    assert not read, read


@COMPILES_ON_CPU
def test_a_qsa_decode_steps_window_writes_and_kept_keys_each_read_a_shards_own_rows():
    """A decode step's window writes (`cached_windows`) and kept keys (`decode_slots`) over four rows an
    Explicit fsdp axis splits beside two Auto data replicas, lowered for B300s: each of their maps over rows
    (`rows_mapped`, the top-k mask's own) places its rows on both axes, each device's one row its own, so
    no device computes a row its data replica holds as well."""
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
        at = call_starts(documents, slots, starts)
        blocks, firsts = cached_windows(spec, blocks, firsts, keys, slots, at, turn, module)
        return decode_slots(spec, query, blocks, firsts, at[:, 0], slots[:, 0], module)

    variables = jax.eval_shape(lambda: indexer.init(jax.random.key(0), jnp.zeros((1, 1, 8), jnp.bfloat16),
                                                    method=lambda module, x: module.pooled(module(x)[1])))
    shapes = (((rows, windows, 16), jnp.bfloat16), ((rows, windows), jnp.int32),
              ((rows, capacity), jnp.int32), ((rows, capacity, 16), jnp.bfloat16),
              ((rows, capacity), jnp.int32), ((rows, 1), jnp.int32),
              ((rows, 1, 2, 16), jnp.bfloat16))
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
    assert maps and all(each == (("data", "fsdp"), 1) for each in maps), maps
