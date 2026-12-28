"""A looped block's later passes reading their first pass's keys over a decode cache (`Loop.pass_kv_window`):
the first pass's whole store read where it lies (`kv_rings.FIRST_PASS`), each later pass's own keys of its
window in a ring (`kv_rings.ring_written`), and a speculative verify's ring kept a token at a time."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import allocated_cache, called_outputs, decode_steps, model_draw
from reference_error import FEWEST_SEEDS, assert_as_exact, dew_path
from test_loop import VOCAB, tiny

from dew.nn import kv_cache
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.kv_cache import STAGED, KVCache
from dew.nn.staged_steps import committed

ROWS, LENGTH, PROMPT = 2, 12, 4


def _looped(window: int, **fields):
    """A two-layer decoder looping its layers over three passes, each later pass's attention reading its
    first pass's keys beside its own of the last `window + 1` places."""
    return tiny(dtype="float32", loop=Loop(3, step_norm=False, pass_kv_window=window), **fields)


def _calls(model, calls):
    """`model`'s cached calls over a row's tokens, each `(lo, hi)` its tokens `lo` to `hi` after the call
    before (`decode_steps`), their logits joined along the sequence."""
    made, step = decode_steps(model)

    def run(variables, ids):
        cache, outputs = made(variables, ids.shape[0]), []
        for lo, hi in calls:
            logits, cache = step(variables, cache, ids[:, lo:hi])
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
