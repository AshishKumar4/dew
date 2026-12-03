"""A diagonal linear recurrence (`dew.nn.kernels.diagonal_scan`: HGRN's, fla's `chunk_hgrn`),
`h_t = exp(g_t) h_{t-1} + x_t` a channel, held to the token recurrence on the portable math and on the
template's kernels (`templates.recurrence.diagonal`, interpreted off a GPU) (row 1453)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets
from jax.sharding import Mesh, PartitionSpec as P
from reference_error import FEWEST_SEEDS, assert_as_exact

from dew.nn.kernels import diagonal_scan, generation
from dew.nn.kernels.selection import KernelRefused
from dew.nn.kernels.templates.recurrence import walks

ROWS, CHANNELS = 2, 256

INTERPRETED = interprets()

ROUTES = {"portable": "xla", "kernels": "mosaic_gpu"}


def token_by_token(x, g, state, starts):
    """The recurrence a token at a time, as fla's naive HGRN writes it (fla/ops/hgrn/naive.py): each
    token's state `exp(g_t) h_{t-1} + x_t` its output, the last the final state; a document's first token
    (`starts`) its own write alone."""
    def step(h, token):
        x_t, g_t, first = token
        h = jnp.where(first[:, None], x_t, jnp.exp(g_t) * h + x_t)
        return h, h

    final, out = jax.lax.scan(step, state, (jnp.moveaxis(x, 1, 0), jnp.moveaxis(g, 1, 0), starts.T))
    return jnp.moveaxis(out, 0, 1), final


def differentiated(fn):
    """`fn(x, g, state, starts)` as `run(x, g, state, starts, cotangents)`, which returns its output and final
    state and the gradients of `x`, `g` and `state` under the cotangents (`starts` is no input of a
    gradient)."""
    def run(x, g, state, starts, cotangents):
        out, pull = jax.vjp(lambda x, g, state: fn(x, g, state, starts), x, g, state)
        return out, *pull(cotangents)

    return run


def routed(route: str):
    """`diagonal_scan` on `route`'s kernel, the kernels interpreted off a GPU at an H100's facts
    (`generation.assumed`'s `interpreted`: 64 tokens a span)."""
    def scan(x, g, state, starts):
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
              generation.chosen(diagonal_scan=ROUTES[route])):
            return diagonal_scan(x, g, state, starts=starts)

    return scan


def stepped(x, g, state, starts):
    """The token recurrence at the call's dtype: fp32 states, the outputs rounded to `x`'s dtype."""
    out, final = token_by_token(x.astype(jnp.float32), g, state, starts)
    return out.astype(x.dtype), final


def draws(length: int, dtype, packed: bool):
    """A seed's inputs, their outputs' cotangents last (`differentiated`'s): writes normal in `dtype`, log
    forget gates `log sigmoid(n + 2)` (HGRN's forget gate a sigmoid, most near one), a state entering,
    fp32, and each row's documents' first tokens, a row's first among them where `packed`."""
    def draw(seed):
        rng = np.random.default_rng([1453, seed, length])
        x = rng.standard_normal((ROWS, length, CHANNELS))
        g = -np.logaddexp(0.0, -(rng.standard_normal((ROWS, length, CHANNELS)) + 2.0))
        state = rng.standard_normal((ROWS, CHANNELS))
        starts = np.zeros((ROWS, length), bool)
        if packed:
            starts[:, 0] = [True, False]
            starts[:, rng.integers(1, length, size=3)] = True
        cotangents = (rng.standard_normal(x.shape).astype(dtype),
                      rng.standard_normal(state.shape).astype(np.float32))
        return x.astype(dtype), g.astype(np.float32), state.astype(np.float32), starts, cotangents
    return draw


@pytest.mark.parametrize('packed', [False, True], ids=['one document', 'packed'])
@pytest.mark.parametrize('length', [9, 64, 150], ids=['a turn', 'a span', 'three spans'])
@pytest.mark.parametrize('dtype', [np.float32, jnp.bfloat16], ids=['fp32', 'bf16'])
@pytest.mark.parametrize('route', list(ROUTES))
def test_a_diagonal_scan_is_as_exact_as_its_token_recurrence(route, dtype, length, packed):
    """The diagonal recurrence on each route, the kernels' walks over one span and over several: its output,
    final state and the gradients of its writes, gates and entering state on par from float64 with the
    token recurrence at the call's dtype (check 1), the truth the token recurrence in float64."""
    assert_as_exact(jax.jit(differentiated(routed(route))), jax.jit(differentiated(stepped)),
                    draws(length, dtype, packed),
                    f"a diagonal scan on the {route}, {length} tokens in {jnp.dtype(dtype).name}", seeds=16,
                    truth_fn=jax.jit(differentiated(token_by_token)))


GATES = {"-2 over a span": [-2.0] * 64, "-44 then -64": [-44.0, -64.0], "-0.5 then -87.25": [-0.5, -87.25]}
"""The first span's log decays of each span-underflow case: their sum below float32's normal exponents, a
state of 2^100 through them normal."""


@pytest.mark.parametrize('gates', list(GATES))
def test_a_spans_decay_below_float32s_range_carries_a_normal_state(gates):
    """ReviewRecurrenceBatch's span underflows: a state of 2^100 decayed by the first span's log decays
    (`GATES`), then held, is normal on every later span: the kernels carry the first span's decay, e^-128,
    e^-108 or e^-87.75, past float32's least normal 2^-126 (`diagonal._decayed`, its mantissa held in `[1,
    2)`) and are on par with the token recurrence from float64 (check 1), where a span's decay held as one
    float32, or its mantissa raised only after a product or to `[1/2, 1]`, flushed to zero and the later spans
    entered from nothing."""
    def draw(seed):
        rng = np.random.default_rng([1453, 1, seed])
        g = np.zeros((ROWS, 300, CHANNELS))
        decays = np.asarray(GATES[gates])
        g[:, :decays.size] = decays[:, None] + 0.001 * rng.standard_normal((ROWS, decays.size, CHANNELS))
        state = 2.0 ** 100 * (1.0 + 0.1 * rng.standard_normal((ROWS, CHANNELS)))
        cotangents = (rng.standard_normal(g.shape).astype(np.float32),
                      rng.standard_normal(state.shape).astype(np.float32))
        return (np.zeros(g.shape, np.float32), g.astype(np.float32), state.astype(np.float32),
                np.zeros((ROWS, 300), bool), cotangents)

    assert_as_exact(jax.jit(differentiated(routed("kernels"))), jax.jit(differentiated(stepped)), draw,
                    "a span's decay below float32's range", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(differentiated(token_by_token)))


def test_a_cancelled_sum_keeps_a_least_normal_write_after_it():
    """ReviewRecurrenceBatch's raised-sum cancellation: writes of 2^126 and -2^126, then 2^-126, every gate
    zero, every later write zero, over three spans: the first span's sum from zero rises past 2^64 and
    cancels, and the least normal write after it is every later output and the final state, exactly; a sum
    raised and never lowered back took the write lowered by 2^64 and lost it."""
    x = np.zeros((ROWS, 150, CHANNELS), np.float32)
    x[:, 0], x[:, 1], x[:, 2] = 2.0 ** 126, -(2.0 ** 126), 2.0 ** -126
    zeros = np.zeros((ROWS, CHANNELS), np.float32)
    out, final = jax.jit(routed("kernels"))(x, np.zeros(x.shape, np.float32), zeros,
                                            np.zeros((ROWS, 150), bool))
    np.testing.assert_array_equal(np.asarray(out[:, 2:]), 2.0 ** -126)
    np.testing.assert_array_equal(np.asarray(final), 2.0 ** -126)


def test_a_running_sum_takes_a_documents_subnormal_first_write_unflushed():
    """ReviewRecurrenceBatch's flush-to-zero catch: a document's first write of 2^-127 into a span's running
    sum (`walks.summed_on`) is the sum exactly at scale zero, where passed on as itself times one it flushed
    to zero under the CPU's flush-to-zero arithmetic (a summary of a document starting at a span's last
    token)."""
    zero = np.zeros(CHANNELS, np.float32)
    value, scale = jax.jit(lambda term: walks.summed_on((zero, zero), zero + 1.0, term, zero == 0.0))(
        np.full(CHANNELS, 2.0 ** -127, np.float32))
    np.testing.assert_array_equal(np.asarray(value), 2.0 ** -127)
    np.testing.assert_array_equal(np.asarray(scale), 0.0)


def test_a_write_after_a_raised_and_decayed_sum_keeps_its_place():
    """ReviewRecurrenceBatch's term alignment: writes of 2^64 and 2^-63, the second's gate about -87.25, then
    no writes and unit gates over three spans: the first span's sum is raised, decayed to about 2^-62 at its
    raised scale, and the write joins it at the decayed sum's own scale (`walks.summed_on` raises it again
    first), on par with the token recurrence from float64 (check 1), where the write aligned to the raised
    scale fell below float32's range and was lost."""
    def draw(seed):
        rng = np.random.default_rng([1453, 4, seed])
        x = np.zeros((ROWS, 150, CHANNELS))
        x[:, 0], x[:, 1] = 2.0 ** 64, 2.0 ** -63
        g = np.zeros(x.shape)
        g[:, 1] = -87.25 + 0.01 * rng.standard_normal((ROWS, CHANNELS))
        cotangents = (rng.standard_normal(x.shape).astype(np.float32),
                      rng.standard_normal((ROWS, CHANNELS)).astype(np.float32))
        return (x.astype(np.float32), g.astype(np.float32), np.zeros((ROWS, CHANNELS), np.float32),
                np.zeros((ROWS, 150), bool), cotangents)

    assert_as_exact(jax.jit(differentiated(routed("kernels"))), jax.jit(differentiated(stepped)), draw,
                    "a write after a raised and decayed sum", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(differentiated(token_by_token)))


@pytest.mark.mesh(devices=2)
def test_the_kernels_refuse_a_checked_shard_map_whose_gates_alone_vary():
    """ReviewRecurrenceBatch's selector variation: inside a `shard_map` that checks varying axes, writes
    whole beside gates split by row vary the call, so the kernels named refuse it, where a selector reading
    the writes' variation alone took them."""
    def run(x, g):
        return routed("kernels")(x, g, None, None)[0]

    mapped = jax.shard_map(run, mesh=Mesh(np.asarray(jax.devices()[:2]), ("data",)),
                           in_specs=(P(), P("data")), out_specs=P("data"), check_vma=True)
    with pytest.raises(KernelRefused):
        jax.jit(mapped)(np.zeros((1, 9, CHANNELS), np.float32), np.zeros((2, 9, CHANNELS), np.float32))


