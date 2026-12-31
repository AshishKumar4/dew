"""A looped block's later passes reading their first pass's keys over a decode cache (`Loop.pass_kv_window`):
the first pass's whole store read where it lies (`kv_rings.FIRST_PASS`), each later pass's own keys of its
window in a ring (`kv_rings.ring_written`), and a speculative verify's ring kept a token at a time."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER, allocated_cache, called_outputs, decode_steps, model_draw
from reference_error import FEWEST_SEEDS, assert_as_exact, dew_path
from test_cache_opening import assert_opens_as_it_decodes
from test_loop import VOCAB, tiny

from dew._rime.composites import attention as rime_attention
from dew.layout import coordinates
from dew.nn import attention_rime, kv_cache, kv_rings
from dew.nn.attention_masks import spans as key_spans
from dew.nn.attention_terms import RelativeBias
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kernels import generation
from dew.nn.kv_cache import STAGED, KVCache, materialized, reaching
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers import AttentionMixer
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer
from dew.nn.staged_steps import committed
from dew.registry import mixers

ROWS, LENGTH, PROMPT = 2, 12, 4


def _looped(window: int, **fields):
    """A two-layer decoder looping its layers over three passes, each later pass's attention reading its
    first pass's keys beside its own of the last `window + 1` places."""
    return tiny(dtype="float32", loop=Loop(3, step_norm=False, pass_kv_window=window), **fields)


def _calls(model, calls, *, sliced=None, **whole):
    """`model`'s cached calls over a row's tokens, each `(lo, hi)` its tokens `lo` to `hi` after the call
    before (`decode_steps`), their logits joined along the sequence: `sliced` the call's inputs over the
    whole row (`attention_mask`, `block_groups`), each call its own of them, and `whole` those every call
    takes as they are (a cache's key validity over its slots, a row's count of passes)."""
    made, step = decode_steps(model)

    def run(variables, ids):
        cache, outputs = made(variables, ids.shape[0]), []
        for lo, hi in calls:
            logits, cache = step(variables, cache, ids[:, lo:hi], **whole,
                                 **{name: field[:, lo:hi] for name, field in (sliced or {}).items()})
            outputs.append(logits)
        return jnp.concatenate(outputs, axis=1)

    return run


def _uncached(model, calls, *, prefixed=None, **whole):
    """`model`'s uncached forward at each of `calls` over the sequence up to its last token, at the width the
    call reads (`called_outputs`): a cached call's reference, `prefixed` its inputs over the whole row cut
    to the forward's tokens, `whole` those it takes as they are."""
    forward = jax.jit(model.apply)

    def run(variables, ids):
        return called_outputs(lambda length: forward(variables, ids[:, :length], **whole, **{
            name: field[:, :length] for name, field in (prefixed or {}).items()}), calls)

    return run


CALLS = {"a token at a time": [(0, PROMPT), *((at, at + 1) for at in range(PROMPT, LENGTH))],
         "in chunks": [(0, PROMPT), (PROMPT, 7), (7, 10), (10, LENGTH)]}
"""A prefill, then the rest one token a call or three; past a window's ring of three slots either way."""


@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
@pytest.mark.parametrize("cache", [KVCache(), KVCache(page_size=4)], ids=["dense", "paged"])
@pytest.mark.parametrize("calls", list(CALLS))
@pytest.mark.parametrize("window", [0, 2])
def test_a_loops_later_passes_decode_as_their_uncached_calls_read_both_sources(stack_scan, cache, calls,
                                                                                window):
    """Each later pass's cached call reads its first pass's store of its layer where it lies (dense or paged,
    its layers one scan or apart) and its own keys of its window from its ring and the call, which wraps
    over the sequence: its logits on par with the uncached forward's at each call (check 1), which reads
    the first pass's keys beside its own."""
    looped = _looped(window, kv_cache=cache)
    split = CALLS[calls]
    wide = looped.clone(dtype=jnp.float64)
    assert_as_exact(_calls(looped, split), dew_path(_uncached(looped, split)),
                    model_draw(looped, (ROWS, LENGTH), VOCAB),
                    f"a loop's later passes decoded {calls}, {window} back, {stack_scan}, {cache}",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(wide.apply))


def _verified(model, block: int, kept: int):
    """`model`'s prefill, then one staged call verifying the next `block` tokens (`kv_cache.staged`) whose
    first `kept` each row keeps (`staged_steps.committed`), then the rest a token at a time from there: the
    logits of each token kept."""
    made, step = decode_steps(model)

    @jax.jit
    def verify(variables, cache, ids):
        with kv_cache.staged():
            logits, held = model.apply({**variables, "cache": cache}, ids, decode=True,
                                       mutable=["cache", STAGED])
        # A staged call writing no state but at its tokens' places keeps no collection of steps.
        return logits, held["cache"], held.get(STAGED, {})

    def run(variables, ids):
        logits, cache = step(variables, made(variables, ids.shape[0]), ids[:, :PROMPT])
        checked, after, steps = verify(variables, cache, ids[:, PROMPT:PROMPT + block])
        cache = committed(cache, after, steps, jnp.full((ids.shape[0],), kept, jnp.int32))
        outputs = [logits, checked[:, :kept]]
        for at in range(PROMPT + kept, ids.shape[1]):
            logits, cache = step(variables, cache, ids[:, at:at + 1])
            outputs.append(logits)
        return jnp.concatenate(outputs, axis=1)

    return run


def test_a_later_passs_ring_keeps_a_verifys_accepted_tokens_alone():
    """A verify of four tokens keeping two leaves each later pass's ring as the two left it: the rejected
    two wrote the slots of places its next queries read (a ring of three slots), and every later step's
    logits are on par with the uncached forward's at its call (check 1)."""
    looped, block, kept = _looped(2), 4, 2
    forward = jax.jit(looped.apply)

    def uncached(variables, ids):
        def at(length, lo, hi):
            return forward(variables, ids[:, :length])[:, lo:hi]
        steps = [at(position + 1, position, position + 1) for position in range(PROMPT + kept, LENGTH)]
        return jnp.concatenate([at(PROMPT, 0, PROMPT), at(PROMPT + block, PROMPT, PROMPT + kept), *steps],
                               axis=1)

    assert_as_exact(_verified(looped, block, kept), dew_path(uncached),
                    model_draw(looped, (ROWS, LENGTH), VOCAB), "a later pass's ring past a rejected verify",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(looped.clone(dtype=jnp.float64).apply))


def test_a_later_passs_cache_holds_its_windows_places_alone():
    """A later pass keeps `pass_kv_window + 1` places of its own keys a row however long its cache is, while
    its first pass keeps its every place: the cache of 64 places a row outgrows the cache of 16 by the
    first pass's store alone."""
    def held(capacity: int) -> dict[str, int]:
        looped = _looped(2, max_seq_len=capacity)
        variables, _ = model_draw(looped, (ROWS, PROMPT), VOCAB)(0)
        cache = allocated_cache(looped, variables, ROWS)
        return {name: sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(entry))
                for name, entry in cache.items()}

    short, long = held(16), held(64)
    first = {f"layers_{index}" for index in range(2)}
    assert set(short) == set(long) and first < set(short)
    assert all(long[name] == short[name] for name in set(short) - first), (short, long)
    assert all(long[name] > short[name] for name in first), (short, long)


PADDED = {"one call": ([(0, 3)], (1, 0, 1)),
          "after its ring wraps": ([(0, 2), (2, 3), (3, 4), (4, 5), (5, 8)], (1, 1, 1, 1, 1, 1, 0, 1))}
"""Rows of a padding token (0 in their tokens' validity): their calls `(lo, hi)`, and a ring of two slots
that a token at a time wraps past before the padded call."""


@pytest.mark.parametrize("case", list(PADDED))
def test_a_later_passs_window_counts_a_rows_real_tokens_across_a_padding_hole(case):
    """A row holding a padding token: a later real token's own keys of a window of one are its own and the
    real token before the padding, the cache's places counting real tokens alone, as its uncached call's
    windows count them (`pass_keys.real_tokens`), its ring laid oldest first however often it wrapped
    (`pass_keys.in_window`): every real token's logits on par (check 1)."""
    calls, valid = PADDED[case]
    looped, mask = _looped(1), jnp.asarray([valid] * ROWS)
    # The real tokens' places as 32-bit indices, which index alike in both widths a check's arms trace at.
    real = np.flatnonzero(valid).astype(np.int32)
    cached = _calls(looped, calls, sliced={"attention_mask": mask})

    def uncached(model):
        forward = jax.jit(model.apply)
        return lambda variables, ids: called_outputs(lambda length: forward(
            variables, ids[:, :length], attention_mask=mask[:, :length]), calls)[:, real]

    assert_as_exact(lambda variables, ids: cached(variables, ids)[:, real], dew_path(uncached(looped)),
                    model_draw(looped, (ROWS, len(valid)), VOCAB),
                    f"a later pass's window across a padding hole, {case}", seeds=FEWEST_SEEDS,
                    truth_fn=uncached(looped.clone(dtype=jnp.float64)))


TREE = (-1, -1, 0)
"""A tree of three draft nodes after its root (`dew.sampling.trees.TreeShape`'s parents): two children of the
root and a child of the first, which its sibling lies between."""


def test_a_later_passs_cached_tree_reads_each_nodes_window_over_its_own_ancestors():
    """A cached later pass verifying a tree in one call after a prompt (`dew.sampling.trees.TreeBlock`: each
    node a document continuing its parent's, the root the row's cache): a node's own keys of its window of one
    are its own and its parent's, counted over what it sees (`pass_keys.in_window`), never the sibling the
    call lays between them: each node's logits on par with its own row's uncached forward over the prompt and
    its ancestors (check 1)."""
    from dew.sampling.trees import TreeBlock, TreeShape

    looped, prompt = _looped(1), 4
    shape = TreeShape(TREE)
    made, step = decode_steps(looped)

    def cached(variables, ids):
        cache = made(variables, ids.shape[0])
        _, cache = step(variables, cache, ids[:, :prompt])
        at = jnp.full((ids.shape[0],), prompt, jnp.int32)
        laid = TreeBlock(shape, at, at).coordinates(jnp.ones((ids.shape[0], 1 + shape.nodes), bool))
        return step(variables, cache, ids[:, prompt:], coordinates=laid)[0]

    def own_rows(model):
        forward = jax.jit(model.apply)

        def run(variables, ids):
            # The root, then each node at its row's end after its ancestors, the root first among them.
            rows = [forward(variables, ids[:, :prompt + 1])[:, -1:]]
            for node in range(shape.nodes):
                fed = [prompt + 1 + each for each in shape.ancestry(node)]
                rows.append(forward(variables, jnp.concatenate(
                    [ids[:, :prompt + 1], ids[:, fed]], axis=1))[:, -1:])
            return jnp.concatenate(rows, axis=1)

        return run

    draw = model_draw(looped, (ROWS, prompt + 1 + shape.nodes), VOCAB)
    assert_as_exact(cached, dew_path(own_rows(looped)), draw, "a later pass's cached tree",
                    seeds=FEWEST_SEEDS, truth_fn=own_rows(looped.clone(dtype=jnp.float64)))


STATED = {"a mask": "attention_pairwise_mask", "runs": "attention_key_runs",
          "key validity": "attention_key_valid"}
"""A caller's visibility over a cached call's slots, by the field stating it."""


@pytest.mark.parametrize("stated", list(STATED))
def test_a_later_passs_cached_call_stating_visibility_over_its_cache_is_refused(stated):
    """A cached later pass whose call states a visibility over its cache's slots (`STATED`), which may hide
    from a query the keys of its window its ring of its row's last places no longer holds: refused by name
    as it is traced (`pass_keys.sourced`), held or not; the same call stating none compiles."""
    looped = _looped(1)
    made, step = decode_steps(looped)
    variables, ids = model_draw(looped, (ROWS, 4), VOCAB)(0)
    cache = made(variables, ROWS)
    places = TINY_DECODER["max_seq_len"]
    given = {"attention_pairwise_mask": jnp.ones((ROWS, 4, places), bool),
             "attention_key_runs": jnp.broadcast_to(jnp.asarray([[0, places]]), (ROWS, 4, 1, 2)),
             "attention_key_valid": jnp.ones((ROWS, places), bool)}[STATED[stated]]
    step(variables, cache, ids)
    with pytest.raises(ValueError):
        step(variables, cache, ids, **{STATED[stated]: given})


SHARED = {"a sharer and its provider in the block": {"num_layers": 2, "kv_shared_layers": (1,)},
          "a sharer in the block of a provider before it": {"num_layers": 3, "kv_shared_layers": (1, 2),
                                                             "layers": (1, 3)},
          "a layer after the block sharing a provider in it": {"num_layers": 4, "kv_shared_layers": (3,),
                                                               "layers": (1, 3)}}
"""Where a looped block's layers share keys over a cache: a provider and its sharer both later passes'; a
sharer of a provider every pass reads alike, both sources then its keys; a provider whose later passes'
keys a layer after the block reads whole, as the last pass left them."""


def _shared(case: str):
    fields = dict(SHARED[case])
    layers = fields.pop("layers", None)
    return tiny(dtype="float32", loop=Loop(3, step_norm=False, pass_kv_window=2, layers=layers), **fields)


@pytest.mark.parametrize("case", list(SHARED))
def test_a_loops_shared_keys_decode_as_their_uncached_calls_read_them(case):
    """A layer sharing another's keys reads, in a later pass, its provider's first pass's beside its own of
    its window (`pass_keys.shared_window`), and a layer after the block its provider's last pass's whole
    (`kv_rings.Reading.own`): each step's logits on par with the uncached forward's (check 1)."""
    looped = _shared(case)
    split = CALLS["a token at a time"]
    assert_as_exact(_calls(looped, split), dew_path(_uncached(looped, split)),
                    model_draw(looped, (ROWS, LENGTH), VOCAB), f"shared keys over a cache: {case}",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(looped.clone(dtype=jnp.float64).apply))


def test_a_later_passs_prefill_under_bidirectional_blocks_reads_no_later_key_of_either_source():
    """A prefill of blocks a layer reads bidirectionally (`block_groups`): a later pass reads its first
    pass's store of each query's causal prefix alone, no later key of its block (`pass_keys.cached`), as
    its uncached call does (`pass_keys.windowed`): its logits on par (check 1)."""
    looped = _looped(2, mixer=mixers.build("attention", bidirectional_blocks=True))
    blocks = jnp.asarray(np.arange(LENGTH)[None, :] // 4 + 1).repeat(ROWS, axis=0)
    split = [(0, 8), (8, LENGTH)]
    forward = jax.jit(lambda variables, ids, groups: looped.apply(variables, ids, block_groups=groups))

    def uncached(variables, ids):
        return called_outputs(lambda length: forward(variables, ids[:, :length], blocks[:, :length]), split)

    wide = looped.clone(dtype=jnp.float64)
    assert_as_exact(_calls(looped, split, sliced={"block_groups": blocks}), dew_path(uncached),
                    model_draw(looped, (ROWS, LENGTH), VOCAB),
                    "a later pass's prefill under bidirectional blocks", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(lambda variables, ids: wide.apply(variables, ids, block_groups=blocks)))


@pytest.mark.parametrize("case", ["rings", *SHARED])
def test_a_loops_cache_opens_as_its_later_passes_decode_it(case):
    """A decode over no cache opens each later pass's cache as its role is, a ring or a sharer's provider's
    store whole, before any entry of its own holds (`kv_rings.in_later_pass`): the cache `init_cache`
    opens, a decode over none, a prefill and a step leave alike (`assert_opens_as_it_decodes`)."""
    looped = _looped(2) if case == "rings" else _shared(case)
    variables, _ = model_draw(looped, (ROWS, PROMPT), VOCAB)(0)
    assert_opens_as_it_decodes(looped, variables)


def test_a_loops_branch_named_as_a_first_pass_keeps_its_cache():
    """A looped layer's parallel branch named `first_pass`, in a loop reading no first pass's keys: its cache
    is its own, no first pass's store shown beside it (`kv_rings.with_first`): its decode on par with its
    uncached forward (check 1)."""
    branch = ParallelMixer(branches=(ParallelBranch(kv_rings.FIRST_PASS, AttentionMixer(), 1.0, 1.0),
                                     ParallelBranch("second", AttentionMixer(), 1.0, 1.0)))
    looped = tiny(dtype="float32", mixer=branch, loop=Loop(3, step_norm=False))
    split = CALLS["a token at a time"]
    assert_as_exact(_calls(looped, split), dew_path(_uncached(looped, split)),
                    model_draw(looped, (ROWS, LENGTH), VOCAB), "a branch named as a first pass",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(looped.clone(dtype=jnp.float64).apply))


def test_each_later_passs_step_reads_its_first_passs_pool_where_it_lies_at_a_models_width():
    """A looped decoder at a model's width (eight query heads of 128 over two of keys, its store a paged pool
    of pages of 16) whose rows two H100s split, its one-token step lowered for them (compile-only): each
    Rime decode its later passes launch from the carried state of their own window's keys
    (`pass_keys.carried`) reads the pool's own pages under its rows' table, and no operation of the step
    makes a cache's rows of keys gathered from the pool, so no later pass reads its first pass's keys
    through a copy of them; nor does any count its own keys of its window over the store's length (no scan
    of a row's slots, `pass_keys.in_window` over its ring and the call alone). On a host its calls' logits
    are its uncached forward's, which reads both sources (check 1)."""
    from flax import linen as nn
    from jax.core import ShapedArray
    from jax.extend.mlir import ir
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels.lowered import reached_operations, rime_launch, typed
    from dew.nn.programs import equations

    rows, capacity, head_dim = 2, 96, 128
    looped = tiny(dtype="bfloat16", emb_features=1024, num_heads=8, num_kv_heads=2, head_dim=head_dim,
                  mlp_features=1024, max_seq_len=capacity, kv_cache=KVCache(page_size=16),
                  loop=Loop(3, step_norm=False, pass_kv_window=2))
    ids = jax.ShapeDtypeStruct((rows, 1), jnp.int32)
    variables = jax.eval_shape(lambda: nn.unbox(looped.init(jax.random.key(0), jnp.zeros((rows, 1), int))))
    cache = jax.eval_shape(lambda variables: allocated_cache(looped, variables, rows), variables)

    def step(variables, cache, ids):
        return looped.apply({**variables, "cache": cache}, ids, decode=True, mutable=["cache"])

    lowered = lowered_for(step, (variables, cache, ids), "sm90",
                          Expected((("data", 2),), (P(), P(), P("data")), frozenset()))
    for window, slots in ((2, capacity), (999, 4096)):
        # A step's own window counted over its ring and itself alone: no scan of a row's slots, nor of its
        # ring's pairs, at a window of a model's width too.
        wide = looped.clone(max_seq_len=slots, loop=Loop(3, step_norm=False, pass_kv_window=window))
        drawn = jax.eval_shape(lambda model=wide: nn.unbox(model.init(jax.random.key(0),
                                                                      jnp.zeros((rows, 1), int))))
        held = jax.eval_shape(lambda drawn, model=wide: allocated_cache(model, drawn, rows), drawn)

        def wide_step(variables, cache, ids, model=wide):
            return model.apply({**variables, "cache": cache}, ids, decode=True, mutable=["cache"])

        traced: list = []
        lowered_for(wide_step, (drawn, held, ids), "sm90",
                    Expected((("data", 2),), (P(), P(), P("data")), frozenset()), kept=traced)
        made = [(equation.primitive.name, var.aval.shape) for equation in equations(traced[0].jaxpr.jaxpr)
                for var in equation.outvars if isinstance(var.aval, ShapedArray)]
        assert not [shape for name, shape in made if name.startswith("cum") and slots in shape], window
        assert not [shape for _, shape in made if shape[-2:] == (window + 1, window + 1)], window
    # A pool's pages, each of its heads' slots, whichever of its axes its rows split.
    pages = {tuple(leaf.shape[-3:]) for leaf in jax.tree.leaves(cache)
             if leaf.shape[-1] == head_dim and 16 in leaf.shape[-3:-1]}
    decodes = tuple(f"rime.attention_decode_{launch}" for launch in ("direct", "split_kv", "merge"))

    def decode(operation):
        # A decode launch: whether it starts from a carried state (`initial`, a later pass's, which a split
        # decode's merge folds in), and the keys it reads, a merge none.
        launch = rime_launch(operation)
        if launch not in decodes:
            return None
        stated = ir.DictAttr(operation.attributes["composite_attributes"])
        return "initial" in stated, None if launch == decodes[2] else typed(operation.operands)[1][0]

    launched = reached_operations(lowered, decode)
    assert any(initial for initial, _ in launched), launched
    read = [keys for _, keys in launched if keys is not None]
    assert read and all(len(keys) == 4 and keys[-3:] in pages for keys in read), (pages, launched)
    made = [shape for shapes in reached_operations(lowered, lambda operation: typed(operation.results))
            for shape, _ in shapes]
    gathered = [shape for shape in made
                if len(shape) == 4 and capacity in shape[1:3] and shape[-1] == head_dim]
    assert not gathered, gathered

    split = CALLS["in chunks"]
    assert_as_exact(_calls(looped, split), dew_path(_uncached(looped, split)),
                    model_draw(looped, (ROWS, LENGTH), VOCAB), "a later pass's step at a model's width",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(looped.clone(dtype=jnp.float64).apply))


def _carried_merged(query, keys, values, lengths, carried):
    """One query a row `[rows, heads, head_dim]` over its first `lengths` keys of `keys` and `values` `[rows,
    capacity, kv_heads, ...]` from a `carried` state (the softmax's before the first key: `[rows, heads, 1]`
    natural statistics, `[rows, 1, heads, Dv]` values): the keys' own softmax state and the carried one
    merged as a split's merge joins them (`means.merged_state`), each written out."""
    from dew.nn import means
    from dew.nn.precision import at_least_fp32

    # At least fp32, a float64 call's own: the gate's truth widens every operand.
    heads, width = query.shape[1:]
    groups, wide = heads // keys.shape[2], at_least_fp32(query.dtype)
    logits = jnp.einsum("rhd,rkhd->rhk", query.astype(wide),
                        jnp.repeat(keys, groups, axis=2).astype(wide)) * jnp.asarray(width ** -0.5, wide)
    logits = jnp.where((jnp.arange(keys.shape[1])[None] < lengths[:, None])[:, None], logits, -jnp.inf)
    anchor = jnp.max(logits, axis=-1)
    weights = jnp.exp(logits - anchor[..., None])
    total = jnp.sum(weights, axis=-1)
    held = jnp.repeat(values, groups, axis=2).astype(wide)
    own = means.finished(jnp.einsum("rhk,rkhd->rhd", weights, held), total)
    earlier = means.finished(carried.acc[:, 0].astype(wide), carried.total[..., 0])
    outputs, totals, anchors = (jnp.stack(each, axis=2) for each in zip(
        (own, total, anchor), (earlier, carried.total[..., 0], carried.m[..., 0]), strict=True))
    return means.merged_state(outputs, totals, anchors, means.Units(), axis=2)[0].astype(query.dtype)


@pytest.mark.parametrize("order", ["outputs", "gradients"])
def test_rimes_decode_from_a_carried_state_is_the_carried_meaning(order):
    """Rime's decode from a carried state (`attention_rime.decode`'s `carried`, the direct launch's meaning
    on a host, which a paged decode's gathered meaning reads, `kv_cache._gathered_attention`) computes what
    the store's rows from that state mean: the softmax over the carried keys and the cache's, merged
    (`_carried_merged`, check 1), and its gradients with respect to the query, the cache and every part of
    the carried state (its running maximum, total and values) are that meaning's."""
    rows, heads, kv_heads, width, capacity = 2, 4, 2, 16, 12

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 7)
        query = jax.random.normal(keys[0], (rows, heads, width), jnp.bfloat16)
        cache = [jax.random.normal(key, (rows, capacity, kv_heads, width), jnp.bfloat16)
                 for key in keys[1:3]]
        lengths = jnp.asarray([capacity - 3, capacity])
        carried = (jax.random.normal(keys[3], (rows, heads, 1)),
                   jnp.exp(jax.random.normal(keys[4], (rows, heads, 1))),
                   jax.random.normal(keys[5], (rows, 1, heads, width)))
        drawn = (query, *cache, lengths, carried)
        return drawn if order == "outputs" else (*drawn, jax.random.normal(keys[6], query.shape))

    def rime(query, key, value, lengths, carried):
        spans = key_spans(1, capacity, rows, lengths=lengths)
        return attention_rime.decode(query[:, None], rime_attention.DecodeCache(key, value), spans,
                                     carried=rime_attention.Carried(*carried))[:, 0]

    def meaning(query, key, value, lengths, carried):
        return _carried_merged(query, key, value, lengths, rime_attention.Carried(*carried))

    def ordered(decode):
        if order == "outputs":
            return jax.jit(decode)

        def gradients(query, key, value, lengths, carried, cotangent):
            def loss(query, key, value, carried):
                out = decode(query, key, value, lengths, carried)
                return jnp.sum(out.astype(cotangent.dtype) * cotangent)
            return jax.grad(loss, argnums=(0, 1, 2, 3))(query, key, value, carried)
        return jax.jit(gradients)

    assert_as_exact(ordered(rime), dew_path(ordered(meaning)), draw,
                    f"Rime's decode from a carried state, {order}", seeds=FEWEST_SEEDS)


def test_a_later_passs_step_outside_fp32_softmax_reads_both_sources_as_its_uncached_call():
    """A looped decoder whose softmax runs outside fp32 (`force_fp32_for_softmax=False`), which no paged
    decode takes (`kv_cache.RIME_PAGED`'s requirements): a later pass's one-token step of its attention,
    traced for an H100 over its first pass's store and its own ring given apart, reads both, each live in
    its output (no dead code over either's keys); and on a host the model's cached calls a token at a time,
    past its ring's three slots, are its uncached forward's, which reads both sources (check 1)."""
    from jax._src.interpreters import partial_eval
    from jax.sharding import Mesh

    rows, features = 2, 128
    module = CausalSelfAttention(ctx=MixerContext(
        emb_features=features, num_heads=4, num_kv_heads=2, head_dim=64, max_seq_len=64, dtype=jnp.bfloat16,
        force_fp32_for_softmax=False, pass_kv="first", pass_kv_window=2))
    token = jnp.zeros((rows, 1, features), jnp.bfloat16)
    params = jax.eval_shape(lambda: module.init(jax.random.key(0), token, MixerCall()))
    first, own = (jax.eval_shape(lambda later=later: materialized(module.cache_spec(rows, later=later)))
                  for later in (False, True))

    def later_step(params, first, own, token):
        with kv_rings.later_pass():
            return module.apply({**params, "cache": {**own, kv_rings.FIRST_PASS: first}}, token,
                                MixerCall(decode=True), mutable=["cache"])[0]

    given = (params, first, own, token)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        traced = jax.make_jaxpr(later_step)(*given)
    _, used = partial_eval.dce_jaxpr(traced.jaxpr, used_outputs=True)
    live = [(path[0].idx, jax.tree_util.keystr(path)) for (path, _), kept in
            zip(jax.tree_util.tree_leaves_with_path(given), used, strict=True) if kept]
    assert any(source == 1 and "cached_key" in name for source, name in live), live
    assert any(source == 2 and "ring_key" in name for source, name in live), live

    looped = tiny(dtype="bfloat16", emb_features=features, num_heads=4, num_kv_heads=2, head_dim=64,
                  mlp_features=128, max_seq_len=64, loop=Loop(3, step_norm=False, pass_kv_window=2),
                  force_fp32_for_softmax=False)
    split = CALLS["a token at a time"]
    assert_as_exact(_calls(looped, split), dew_path(_uncached(looped, split)),
                    model_draw(looped, (ROWS, LENGTH), VOCAB), "a later pass's step outside fp32 softmax",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(looped.clone(dtype=jnp.float64).apply))


@pytest.mark.parametrize("heads", [True, False], ids=["each-head", "every-row"])
def test_a_later_passs_cached_calls_read_a_position_bias_at_each_keys_slot(heads):
    """A layer's position bias over its paged cache's 16 slots (`AttentionMetadata.position_bias`), a head's
    own `[1, H, Q, K]` or one `[Q, K]` every row and head reads, its calls reaching 8 of them
    (`kv_cache.reaching`): a later pass's cached call reads it at its first pass's store's slots and at its
    own keys' of its window (`pass_keys.both`), as its uncached passes read it over their own tokens: each
    call's output on par (check 1), a chunk of other than its rows' count of queries among them."""
    capacity, length, rows, features = 16, 7, 2, 32
    calls = [(0, 4), (4, 5), (5, 7)]

    def layer(dtype):
        return CausalSelfAttention(ctx=MixerContext(
            emb_features=features, num_heads=4, num_kv_heads=2, head_dim=8, max_seq_len=capacity,
            dtype=dtype, kv_cache=KVCache(page_size=4), pass_kv="first", pass_kv_window=1))

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        params = layer(jnp.float32).init(keys[0], jnp.zeros((rows, length, features)), MixerCall())
        first, later = (jax.random.normal(at, (rows, length, features)) for at in keys[1:3])
        return params, first, later, jax.random.normal(keys[3], ((1, 4) if heads else ()) + (capacity,) * 2)

    def cached(params, first, later, table):
        # The first pass's call, then the later pass's beside its store (`kv_rings.with_first`'s form).
        module, outputs = layer(jnp.float32), []
        held, own = materialized(module.cache_spec(rows)), materialized(module.cache_spec(rows, later=True))
        for lo, hi in calls:
            call = MixerCall(decode=True, metadata=AttentionMetadata(position_bias=table[..., lo:hi, :]))
            with reaching(8):
                held = module.apply({**params, "cache": held}, first[:, lo:hi], call,
                                    mutable=["cache"])[1]["cache"]
                with kv_rings.later_pass():
                    out, made = module.apply({**params, "cache": {**own, kv_rings.FIRST_PASS: held}},
                                             later[:, lo:hi], call, mutable=["cache"])
            own = kv_rings.without_first(made["cache"], ((),))
            outputs.append(out)
        return jnp.concatenate(outputs, axis=1)

    def uncached(dtype):
        module = layer(dtype)

        def passes(params, first, later, table):
            def upto(length):
                store = {}
                call = MixerCall(metadata=AttentionMetadata(position_bias=table[..., :length, :length]),
                                 kv_store=store)
                module.apply(params, first[:, :length], call)
                return module.apply(params, later[:, :length], dataclasses.replace(call, kv_store=store))
            return called_outputs(upto, calls)
        return passes

    assert_as_exact(jax.jit(cached), dew_path(jax.jit(uncached(jnp.float32))), draw,
                    "a later pass's position bias over a reaching cache", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(uncached(jnp.float64)))


def test_a_dense_server_prefills_a_loop_reading_its_first_passs_keys_in_chunks():
    """A dense server (`DenseKV`) prefilling a looped decoder whose later passes read their first pass's keys
    (`Loop.pass_kv_window`) in chunks of four tokens, its admitting step a forward of its own (the mixed step
    takes no such loop, `mixed_attention_refusal`), each later chunk going on from its row's earlier keys:
    it draws what the lone task draws and scores each token on par with a full forward (check 1,
    `assert_served_as_exact`)."""
    from model_support import Digits, initialized
    from serving_support import Served, assert_served_as_exact

    from dew.inference.serving_caches import DenseKV
    from dew.inference.tasks import RunProcessor, TextGeneration
    from dew.sampling import Sampling

    model = _looped(1, vocab_size=13, max_seq_len=64)
    task = TextGeneration(model, initialized(model), RunProcessor(Digits()), sampling=Sampling(temperature=0))
    assert_served_as_exact(task, (Served(7), Served(10)), "a dense server's chunks over first-pass keys",
                           serving={"slots": 2, "capacity": 64, "cache": DenseKV(), "chunk": 4},
                           seeds=(FEWEST_SEEDS, FEWEST_SEEDS))


SHIFTED = np.broadcast_to(np.arange(LENGTH, dtype=np.int32) + 5, (ROWS, LENGTH))
"""A row's tokens at places five past their slots."""


def _shifted(lo: int, hi: int):
    """The coordinates of a call of a row's tokens `lo` to `hi` at their places (`SHIFTED`)."""
    return coordinates(positions=jnp.asarray(SHIFTED[:, lo:hi]))


def _shifted_calls(model, calls):
    """`_calls` of `model`, each call's tokens at their places past their slots (`_shifted`)."""
    made, step = decode_steps(model)

    def run(variables, ids):
        cache, outputs = made(variables, ids.shape[0]), []
        for lo, hi in calls:
            logits, cache = step(variables, cache, ids[:, lo:hi], coordinates=_shifted(lo, hi))
            outputs.append(logits)
        return jnp.concatenate(outputs, axis=1)

    return run


def _shifted_forward(model, calls):
    """`_uncached` of `model`, its tokens at their places past their slots (`_shifted`)."""
    run = jax.jit(lambda variables, ids, given: model.apply(variables, ids, coordinates=given))
    return lambda variables, ids: called_outputs(lambda length: run(variables, ids[:, :length],
                                                                    _shifted(0, length)), calls)


def _shifted_truth(model):
    wide = model.clone(dtype=jnp.float64)
    return jax.jit(lambda variables, ids: wide.apply(variables, ids, coordinates=_shifted(0, LENGTH)))


def test_a_later_passs_relative_bias_scores_a_caches_keys_at_their_slots():
    """A later pass's relative bias (`RelativeBias`) over a cache whose tokens lie at places past their slots
    (`SHIFTED`), which ALiBi's keys are read at (`_reads_places`): its cached calls score each key at its
    slot, the store's and its own window's alike (`pass_keys.slots`), as its uncached call scores its
    tokens' (`counted`), never a slot against a place: each call's logits on par (check 1)."""
    mixer = AttentionMixer(relative_bias=RelativeBias(rank=2, extent=6), alibi=True)
    looped = tiny(dtype="float32", mixer=mixer, loop=Loop(3, step_norm=False, pass_kv_window=2))
    split, drawn = CALLS["a token at a time"], model_draw(looped, (ROWS, LENGTH), VOCAB)

    def draw(seed):
        variables, ids = drawn(seed)
        key = jax.random.key(seed)
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: jax.random.normal(jax.random.fold_in(key, len(jax.tree_util.keystr(path))),
                                                 leaf.shape, leaf.dtype)
            if jax.tree_util.keystr(path).endswith("['relative_bank']") else leaf, variables["params"])
        return {**variables, "params": params}, ids

    assert_as_exact(_shifted_calls(looped, split), dew_path(_shifted_forward(looped, split)), draw,
                    "a later pass's relative bias at places past its slots", seeds=FEWEST_SEEDS,
                    truth_fn=_shifted_truth(looped))


def test_a_sharer_of_a_provider_before_its_block_reads_its_window_at_its_slots():
    """A looped layer sharing the keys of a layer before its block, its tokens at places past their slots
    (`SHIFTED`): its later passes' own keys of its window are its provider's at their slots
    (`pass_keys.shared_window`), the provider's store's, never at the tokens' places: each call's logits on
    par with the uncached forward's (check 1)."""
    looped, split = _shared("a sharer in the block of a provider before it"), CALLS["a token at a time"]
    assert_as_exact(_shifted_calls(looped, split), dew_path(_shifted_forward(looped, split)),
                    model_draw(looped, (ROWS, LENGTH), VOCAB),
                    "a prelude provider's sharer at places past its slots", seeds=FEWEST_SEEDS,
                    truth_fn=_shifted_truth(looped))


def test_a_loops_shared_keys_decode_a_count_of_passes_a_row():
    """A looped block whose layer shares its provider's keys, decoded at a count of passes a row (one, then
    three): what a later pass publishes for its block's layers alone stays within the pass
    (`kv_rings.block_left`), so a row running its passes and one holding them leave alike what the layers
    after the block read: each row's logits on par with the uncached forward's at its count (check 1), the
    rows of a forward a count each."""
    looped, counts = _shared("a sharer and its provider in the block"), (1, 3)
    split = CALLS["a token at a time"]
    wide = looped.clone(dtype=jnp.float64)

    def each_row(forward):
        # A forward takes one count a call: each row of the forward at its own count.
        return lambda variables, ids: jnp.stack([forward(count)(variables, ids)[row]
                                                 for row, count in enumerate(counts)])

    assert_as_exact(_calls(looped, split, loop_passes=jnp.asarray(counts)),
                    dew_path(each_row(lambda count: _uncached(looped, split, loop_passes=jnp.int32(count)))),
                    model_draw(looped, (ROWS, LENGTH), VOCAB), "shared keys decoded at a count a row",
                    seeds=FEWEST_SEEDS, truth_fn=each_row(lambda count: jax.jit(
                        lambda variables, ids: wide.apply(variables, ids, loop_passes=jnp.int32(count)))))
