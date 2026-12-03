"""RWKV4's WKV (`dew.nn.kernels.wkv4`, fla's fused_recurrent_rwkv4) on the portable math, one associative
scan of its spans' carries, and on the recurrence template's channel walk (`templates.recurrence.wkv4`): its
output, final carry and gradients on par with fla's recurrence a token at a time from float64, one sequence
and packed documents (check 1)."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets
from jax.sharding import Mesh, PartitionSpec as P
from reference_error import assert_as_exact
from test_recurrence_chunk import hosted

from dew.nn.kernels import generation
from dew.nn.kernels.rwkv4 import recurrent_wkv4, wkv4
from dew.nn.kernels.selection import KernelRefused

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


@pytest.mark.parametrize('packed', [False, True], ids=['one document', 'packed'])
@pytest.mark.parametrize('length', [9, 64, 150], ids=['a turn', 'a span', 'three spans'])
@pytest.mark.parametrize('dtype', [np.float32, jnp.bfloat16], ids=['fp32', 'bf16'])
def test_the_kernels_are_as_exact_as_the_recurrence_a_token_at_a_time(dtype, length, packed):
    """The WKV on the template's channel walk (`templates.recurrence.wkv4`, interpreted off a GPU) over one
    span and over several: its output, final carry and every operand's gradient on par with fla's recurrence
    a token at a time at the call's dtype from float64 (check 1), the backward's in the numerator's and
    denominator's own terms with the running maximum's path."""
    assert_as_exact(jax.jit(differentiated(routed("kernels"))), jax.jit(differentiated(recurrent_wkv4)),
                    wide_draws(length, dtype, packed),
                    f"wkv4 on the kernels, {length} tokens in {jnp.dtype(dtype).name}", seeds=16)


def test_the_kernels_take_keys_and_values_in_the_dtype_they_run_them_in():
    """ReviewRecurrenceBatch's selector dtype: bf16 keys beside fp64 values under x64 run in their common
    dtype, fp64, which the kernels do not take: named, the call is refused, where a selector reading the keys'
    dtype alone took the kernels and ran values of 2^200 in fp32, infinite."""
    channel = np.zeros((WIDE,), np.float64)
    with jax.enable_x64(new_val=True):
        key = jnp.zeros((ROWS, 9, WIDE), jnp.bfloat16)
        value = jnp.full((ROWS, 9, WIDE), 2.0 ** 200, jnp.float64)
        with pytest.raises(KernelRefused):
            routed("kernels")(channel, channel, key, value, None, None)


TIES = {"the last key": (129,), "three keys across a span's end": (63, 64, 65)}
"""Tokens whose keys tie the running maximum aged to them, each case's: the last token's ties the entering
maximum, or three tokens' each tie the one before them, across the first span's end."""


def _carry(alpha, beta, eps):
    """A carry entering every row, `[ROWS, 3, WIDE]` fp32, each value given a channel."""
    return np.stack([np.full((ROWS, WIDE), value) for value in (alpha, beta, eps)], 1).astype(np.float32)


def _kernel_gradients(time_decay, key, value, state, starts, dy, dfinal, time_first=0.0):
    """The kernels' gradients of every operand under `dy` and `dfinal`, the decay and bonus each one value."""
    channel = np.full((WIDE,), 1.0, np.float32)
    run = differentiated(routed("kernels"))
    return run(channel * time_decay, channel * time_first, key, value, state, starts,
               (dy.astype(np.float32), dfinal.astype(np.float32)))[1:]


def test_a_document_cuts_an_infinite_cotangent_from_every_token_before_it():
    """ReviewRecurrenceBatch's severed map: a final carry's cotangent of `(inf, 0, 0)` and a document starting
    at token 100 of 150 (in the second span): every gradient of the tokens before it and of the entering carry
    is exactly 0, where a span's map back multiplied the cut's zero by the infinite cotangent, NaN."""
    rng = np.random.default_rng([1455, 4])
    key = rng.standard_normal((ROWS, 150, WIDE)).astype(np.float32)
    value = rng.standard_normal((ROWS, 150, WIDE)).astype(np.float32)
    starts = np.zeros((ROWS, 150), bool)
    starts[:, 100] = True
    _, _, dkey, dvalue, dstate = _kernel_gradients(0.0, key, value, _carry(0.5, 1.0, 0.0), starts,
                                                   np.zeros(key.shape), _carry(np.inf, 0.0, 0.0))
    for grad in (dkey[:, :100], dvalue[:, :100], dstate):
        np.testing.assert_array_equal(np.asarray(grad), 0.0)


@pytest.mark.mesh(devices=2)
def test_the_kernels_refuse_a_checked_shard_map_whose_values_alone_vary():
    """ReviewRecurrenceBatch's selector variation: inside a `shard_map` that checks varying axes, keys whole
    beside values split by row vary the call, so the kernels named refuse it (a Pallas call states no varying
    type for its results), where a selector reading the keys' variation alone took them."""
    channel = np.zeros((WIDE,), np.float32)

    def run(key, value):
        return routed("kernels")(channel, channel, key, value, None, None)[0]

    mapped = jax.shard_map(run, mesh=Mesh(np.asarray(jax.devices()[:2]), ("data",)),
                           in_specs=(P(), P("data")), out_specs=P("data"), check_vma=True)
    with pytest.raises(KernelRefused):
        jax.jit(mapped)(np.zeros((1, 9, WIDE), np.float32), np.zeros((2, 9, WIDE), np.float32))
