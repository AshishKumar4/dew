"""RWKV4's WKV (`dew.nn.kernels.wkv4`, fla's fused_recurrent_rwkv4) on the portable math, one associative
scan of its spans' carries, and on the recurrence template's channel walk (`templates.recurrence.wkv4`): its
output, final carry and gradients on par with fla's recurrence a token at a time from float64, one sequence
and packed documents (check 1)."""


import jax
import numpy as np
from generation_support import interprets
from test_recurrence_chunk import hosted

from dew.nn.kernels import generation
from dew.nn.kernels.rwkv4 import wkv4

ROWS, LENGTH, CHANNELS = 2, 70, 16
DOCUMENTS = ((0, 23, 40), (9, 48))
"""Each row's packed documents' first tokens: the first row's carry dropped at token 0, the second's
entering its first document."""
SEEDS = {False: 256, True: 512}
"""Each site's declared seeds (one sequence, packed), sized by `seeds_for` on armada."""


def draw(seed: int):
    """The WKV's fp32 operands from `seed` (`hosted`) and a cotangent of its output and final carry: a
    channel's decay and bonus, keys spread over a few units (the running maximum's range), values, and a
    carry entering whose denominator is positive and numerator its values' mean's scale."""
    normal = np.random.default_rng([seed, 1]).standard_normal
    time_decay, time_first = normal((CHANNELS,)), normal((CHANNELS,))
    key, value = 2.0 * normal((ROWS, LENGTH, CHANNELS)), normal((ROWS, LENGTH, CHANNELS))
    beta = np.exp(normal((ROWS, CHANNELS)))
    state = np.stack([beta * normal((ROWS, CHANNELS)), beta, normal((ROWS, CHANNELS))], axis=1)
    cotangent = (normal((ROWS, LENGTH, CHANNELS)), normal((ROWS, 3, CHANNELS)))
    return *(hosted(t) for t in (time_decay, time_first, key, value, state)), jax.tree.map(hosted, cotangent)


INTERPRETED = interprets()

ROUTES = {"portable": "xla", "kernels": "mosaic_gpu"}

WIDE = 128
"""The channels the kernels' cells take: a warpgroup's, a channel a thread (`templates.recurrence.wkv4`)."""


def routed(route: str):
    """`wkv4` on `route`'s kernel, the kernels interpreted off a GPU at an H100's facts
    (`generation.assumed`'s `interpreted`: 64 tokens a span)."""
    def run(time_decay, time_first, key, value, state, starts):
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
              generation.chosen(wkv4=ROUTES[route])):
            return wkv4(time_decay, time_first, key, value, state, starts)

    return run


def differentiated(fn):
    """`fn(time_decay, time_first, key, value, state, starts)` as `run(..., starts, cotangents)`, which
    returns its output and final carry and the gradients of every operand but `starts` under the
    cotangents."""
    def run(time_decay, time_first, key, value, state, starts, cotangents):
        operands = (time_decay, time_first, key, value, state)
        out, pull = jax.vjp(lambda *given: fn(*given, starts), *operands)
        return out, *pull(cotangents)

    return run


def wide_draws(length: int, dtype, packed: bool):
    """A seed's operands at the kernels' width (`WIDE`), `draw`'s spread, keys and values in `dtype`, each
    row's documents' first tokens where `packed` (a row's first among them), and the cotangents last."""
    def wide(seed):
        normal = np.random.default_rng([1455, seed, length]).standard_normal
        time_decay, time_first = normal((WIDE,)), normal((WIDE,))
        key, value = 2.0 * normal((ROWS, length, WIDE)), normal((ROWS, length, WIDE))
        beta = np.exp(normal((ROWS, WIDE)))
        state = np.stack([beta * normal((ROWS, WIDE)), beta, normal((ROWS, WIDE))], axis=1)
        starts = np.zeros((ROWS, length), bool)
        if packed:
            starts[:, 0] = [True, False]
            starts[:, np.random.default_rng([1455, seed]).integers(1, length, size=3)] = True
        cotangents = (normal(key.shape).astype(dtype), normal(state.shape).astype(np.float32))
        return (time_decay.astype(np.float32), time_first.astype(np.float32), key.astype(dtype),
                value.astype(dtype), state.astype(np.float32), starts, cotangents)
    return wide


TIES = {"the last key": (129,), "three keys across a span's end": (63, 64, 65)}
"""Tokens whose keys tie the running maximum aged to them, each case's: the last token's ties the entering
maximum, or three tokens' each tie the one before them, across the first span's end."""


def _carry(alpha, beta, eps):
    """A carry entering every row, `[ROWS, 3, WIDE]` fp32, each value given a channel."""
    return np.stack([np.full((ROWS, WIDE), value) for value in (alpha, beta, eps)], 1).astype(np.float32)


