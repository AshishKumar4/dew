"""A looped block's later passes reading their first pass's keys over a decode cache (`Loop.pass_kv_window`):
the first pass's whole store read where it lies (`kv_rings.FIRST_PASS`), each later pass's own keys of its
window in a ring (`kv_rings.ring_written`), and a speculative verify's ring kept a token at a time."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kernel_matrix import traced_routes
from model_support import allocated_cache, called_outputs, decode_steps, model_draw
from reference_error import FEWEST_SEEDS, assert_as_exact, dew_path
from test_cache_opening import assert_opens_as_it_decodes
from test_loop import VOCAB, tiny

from dew._rime import composites
from dew.nn import attention_rime, kv_cache, kv_rings
from dew.nn.attention_masks import spans as key_spans
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.kernels import generation
from dew.nn.kv_cache import STAGED, KVCache
from dew.nn.mixers import AttentionMixer
from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer
from dew.nn.staged_steps import committed
from dew.registry import mixers

ROWS, LENGTH, PROMPT = 2, 12, 4


def _looped(window: int, **fields):
    """A two-layer decoder looping its layers over three passes, each later pass's attention reading its
    first pass's keys beside its own of the last `window + 1` places."""
    return tiny(dtype="float32", loop=Loop(3, step_norm=False, pass_kv_window=window), **fields)


def _calls(model, calls, **given):
    """`model`'s cached calls over a row's tokens, each `(lo, hi)` its tokens `lo` to `hi` after the call
    before (`decode_steps`), their logits joined along the sequence; `given` the call's other inputs over
    the whole row (`attention_mask`, `block_groups`), each call its own of them."""
    made, step = decode_steps(model)

    def run(variables, ids):
        cache, outputs = made(variables, ids.shape[0]), []
        for lo, hi in calls:
            logits, cache = step(variables, cache, ids[:, lo:hi],
                                 **{name: field[:, lo:hi] for name, field in given.items()})
            outputs.append(logits)
        return jnp.concatenate(outputs, axis=1)

    return run


def _uncached(model, calls):
    """`model`'s uncached forward at each of `calls` over the sequence up to its last token, at the width the
    call reads (`called_outputs`): a cached call's reference."""
    forward = jax.jit(model.apply)
    return lambda variables, ids: called_outputs(lambda length: forward(variables, ids[:, :length]), calls)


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


def test_a_later_passs_window_counts_a_rows_real_tokens_across_a_padding_hole():
    """A row `[1, 0, 1]` (its middle token padding): its last token's own keys of a window of one are its
    own and the row's first token's, the cache's places counting real tokens alone, as its uncached call's
    windows count them (`pass_keys.real_tokens`): the last token's logits on par (check 1)."""
    looped = _looped(1)
    mask = jnp.asarray([[1, 0, 1]] * ROWS)
    cached = _calls(looped, [(0, 3)], attention_mask=mask)
    forward = jax.jit(lambda variables, ids, model=looped: model.apply(variables, ids, attention_mask=mask))
    wide = jax.jit(lambda variables, ids: looped.clone(dtype=jnp.float64).apply(variables, ids,
                                                                                attention_mask=mask))
    assert_as_exact(lambda variables, ids: cached(variables, ids)[:, -1],
                    dew_path(lambda variables, ids: forward(variables, ids)[:, -1]),
                    model_draw(looped, (ROWS, 3), VOCAB), "a later pass's window across a padding hole",
                    seeds=FEWEST_SEEDS, truth_fn=lambda variables, ids: wide(variables, ids)[:, -1])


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
    assert_as_exact(_calls(looped, split, block_groups=blocks), dew_path(uncached),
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


def test_rimes_decode_from_a_carried_state_is_the_carried_meaning():
    """Rime's decode from a carried state (`attention_rime.decode`'s `carried`, the direct launch's meaning
    on a host) computes what the store's rows from that state mean (`kv_rings.carried_attention`): the
    softmax over the carried keys and the cache's, merged (check 1)."""
    rows, heads, kv_heads, width, capacity = 2, 4, 2, 16, 12

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 6)
        query = jax.random.normal(keys[0], (rows, heads, width), jnp.bfloat16)
        cache = [jax.random.normal(key, (rows, capacity, kv_heads, width), jnp.bfloat16)
                 for key in keys[1:3]]
        lengths = jnp.asarray([capacity - 3, capacity])
        carried = (jax.random.normal(keys[3], (rows, heads, 1)),
                   jnp.exp(jax.random.normal(keys[4], (rows, heads, 1))),
                   jax.random.normal(keys[5], (rows, 1, heads, width)))
        return query, *cache, lengths, carried

    def rime(query, key, value, lengths, carried):
        spans = key_spans(1, capacity, rows, lengths=lengths)
        return attention_rime.decode(query[:, None], composites.DecodeCache(key, value), spans,
                                     carried=composites.Carried(*carried))[:, 0]

    def meaning(query, key, value, lengths, carried):
        return kv_rings.carried_attention(query, key, value, lengths, None, None,
                                          composites.Carried(*carried))

    assert_as_exact(jax.jit(rime), dew_path(jax.jit(meaning)), draw, "Rime's decode from a carried state",
                    seeds=FEWEST_SEEDS)


def test_a_later_passs_step_on_a_gpu_reads_its_first_passs_store_where_it_lies():
    """A looped decoder's one-token step traced for an H100: each later pass's attention reads its first
    pass's store through Rime's decode, where the store lies, from the state of its own keys of its window
    (`pass_keys.carried`), the two sources never laid one after the other; a first pass's step over its
    dense store asks no paged decode."""
    looped = tiny(dtype="bfloat16", emb_features=128, num_heads=4, num_kv_heads=2, head_dim=64,
                  mlp_features=128, max_seq_len=64, loop=Loop(3, step_norm=False, pass_kv_window=2))
    variables, ids = model_draw(looped, (ROWS, PROMPT), VOCAB)(0)
    cache = jax.eval_shape(lambda variables: allocated_cache(looped, variables, ROWS), variables)

    def step(variables, cache, ids):
        return looped.apply({**variables, "cache": cache}, ids, decode=True, mutable=["cache"])

    routes = traced_routes("sm90", step, variables, cache, ids[:, :1])
    paged = [route.kernel for route in routes if route.choice is generation.Choice.PAGED_DECODE]
    assert paged and set(paged) == {"rime"}, routes
