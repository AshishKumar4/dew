"""Titans' linear memory and TTT-Linear a mini-batch at a time (`dew.nn.kernels.recurrence_inner`'s forms,
`Titans` and `TTT`), as Dew's in-context memory computes them (each token stepping by its own rate, the
residual around its query): each one's output, final states and every operand's gradient on par with a token
recurrence from float64 (check 1), the recurrence this file's own (its inner gradient the inner loss's by
autodiff, no part of either module's)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P
from reference_error import as_given, assert_as_exact, with_gradients
from test_recurrence_chunk import hosted, sigmoid, unit

from dew.nn.kernels import recurrence_inner

ROWS, LENGTH, HEADS, WIDTH, CHUNK = 2, 40, 2, 16, 16
"""Two whole mini-batches of 16 tokens and a part one."""
SEEDS = 16
"""Each site's declared seeds."""


def ttt_linear(query, key, value, weight, bias, eta, state=None, *, chunk: int = 16, scale=None,
               eps: float = 1e-6, valid=None):
    """TTT-Linear's form (`recurrence_inner.TTT`), as the in-context memory calls it
    (`dew.nn.memory.InContextMemory._mini_batch`): `query`, `key` and `value` `[B, T, H, D]`, the inner loss's
    affine `weight` and `bias` `[H, D]`, the learning rate `eta` `[B, T, H]` and `state` the entering `(W,
    b)` `[B, H, D, D]` and `[B, H, 1, D]` (zeros where None), the queries scaled by `scale` (the keys' width's
    inverse root where None); `(output, (W, b))`."""
    scale = key.shape[-1] ** -0.5 if scale is None else scale
    form = recurrence_inner.TTT(mini_batch=chunk, epsilon=eps)
    return recurrence_inner.chunk(form, recurrence_inner.MiniBatch(
        query, key, value, weight, bias, eta, state=state, valid=valid, scale=scale))


def titans(query, key, value, weight, bias, theta, alpha, eta, state=None, *, chunk: int = 16,
           eps: float = 1e-6, valid=None, coefficient: float = 2.0):
    """Titans' form (`recurrence_inner.Titans`) as fla's reference takes its operands: `query`, `key` and
    `value` `[B, T, H, D]`, the inner loss's affine `weight` and `bias` `[H, D]`, the learning rate `theta`,
    forgetting `alpha` and momentum `eta` `[B, T, H]` (its kept share `1 - alpha` in at least fp32, as the
    token recurrence keeps it), and `state` the entering `(M, S)` `[B, H, D, D]` each (zeros where None);
    `(output, (M, S))`."""
    kept = 1.0 - jnp.asarray(alpha, jnp.promote_types(jnp.result_type(alpha), jnp.float32))
    form = recurrence_inner.Titans(mini_batch=chunk, epsilon=eps, coefficient=coefficient)
    return recurrence_inner.chunk(form, recurrence_inner.MiniBatch(
        query, key, value, weight, bias, theta, momentum=eta, kept=kept, state=state, valid=valid))


def _layer_normed(x, eps: float):
    centered = x - jnp.mean(x, axis=-1, keepdims=True)
    return jnp.divide(centered, jnp.sqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + eps))


def _half_gradient(k, v, readout, weight, bias, eps: float):
    """Half the inner loss `|k + (LN(readout) w + b) - v|^2`'s gradient at `readout`, by autodiff."""
    def loss(at):
        return 0.5 * jnp.sum(((k + (_layer_normed(at, eps) * weight + bias)) - v) ** 2)

    return jax.grad(loss)(readout)


def _read_out(q, out, weight, bias, eps: float):
    """Each query plus its readout's LayerNorm under the affine: the memory's residual around its input."""
    return q + (_layer_normed(out, eps) * weight + bias)


def _tokens_first(work, *xs):
    """Each of `xs` `[B, T, ...]` in `work`, its tokens first."""
    return tuple(jnp.moveaxis(jnp.asarray(x, work), 1, 0) for x in xs)


def titans_by_token(query, key, value, weight, bias, theta, alpha, eta, state=None, *, chunk: int,
                    eps: float = 1e-6):
    """Titans a token at a time as fla's reference walks it, each token's gradient at the memory entering its
    mini-batch (`_half_gradient`), in at least fp32 of its operands."""
    dtype = jnp.result_type(query, key, value)
    work = jnp.promote_types(dtype, jnp.float32)
    tokens = _tokens_first(work, query, key, value, theta, alpha, eta)
    weight, bias = (jnp.asarray(x, work) for x in (weight, bias))
    rows, _, heads, width = jnp.shape(key)
    memory, momentum = ((jnp.zeros((rows, heads, width, width), work),) * 2 if state is None
                        else (jnp.asarray(s, work) for s in state))

    def step(carried, at):
        memory, momentum, anchor = carried
        t, q, k, v, theta, alpha, eta = at
        anchor = jnp.where(t % chunk == 0, memory, anchor)
        u = _half_gradient(k, v, jnp.einsum('bhk,bhkv->bhv', k, anchor), weight, bias, eps)
        momentum = (eta[..., None, None] * momentum
                    - 2.0 * theta[..., None, None] * k[..., :, None] * u[..., None, :])
        memory = (1.0 - alpha)[..., None, None] * memory + momentum
        return (memory, momentum, anchor), jnp.einsum('bhk,bhkv->bhv', q, memory)

    steps = (jnp.arange(tokens[0].shape[0]), *tokens)
    (memory, momentum, _), outs = jax.lax.scan(step, (memory, momentum, memory), steps)
    queries = jnp.moveaxis(tokens[0], 0, 1)
    return _read_out(queries, jnp.moveaxis(outs, 0, 1), weight, bias, eps).astype(dtype), (memory, momentum)


def ttt_by_token(query, key, value, weight, bias, eta, state=None, *, chunk: int, scale=None,
                 eps: float = 1e-6):
    """TTT-Linear a token at a time as Dew's in-context memory steps it: each mini-batch's entering memory and
    bias held, each token's gradient at them (`_half_gradient`), each token stepping the state by its own
    rate times its own gradient and reading the state it leaves, in at least fp32 of its operands."""
    dtype = jnp.result_type(query, key, value)
    work = jnp.promote_types(dtype, jnp.float32)
    q, k, v, eta = _tokens_first(work, query, key, value, eta)
    weight, bias = (jnp.asarray(x, work) for x in (weight, bias))
    rows, _, heads, width = jnp.shape(key)
    q = q * (width ** -0.5 if scale is None else scale)
    memory, offset = ((jnp.zeros((rows, heads, width, width), work), jnp.zeros((rows, heads, 1, width), work))
                      if state is None else (jnp.asarray(s, work) for s in state))

    def step(carried, at):
        memory, offset, entering, entering_offset = carried
        t, q, k, v, eta = at
        start = t % chunk == 0
        entering = jnp.where(start, memory, entering)
        entering_offset = jnp.where(start, offset, entering_offset)
        readout = jnp.einsum('bhk,bhkv->bhv', k, entering) + entering_offset[:, :, 0]
        u = _half_gradient(k, v, readout, weight, bias, eps)
        rate = eta[..., None, None]
        memory = memory - rate * k[..., :, None] * u[..., None, :]
        offset = offset - rate * u[..., None, :]
        out = jnp.einsum('bhk,bhkv->bhv', q, memory) + offset[:, :, 0]
        return (memory, offset, entering, entering_offset), out

    carried = (memory, offset, memory, offset)
    (memory, offset, *_), outs = jax.lax.scan(step, carried, (jnp.arange(q.shape[0]), q, k, v, eta))
    return _read_out(jnp.moveaxis(q, 0, 1), jnp.moveaxis(outs, 0, 1), weight, bias,
                     eps).astype(dtype), (memory, offset)


def operands(form: str, dtype, length: int = LENGTH):
    """A seed's operands of `form` over `length` tokens, queries, keys and values in `dtype` (`hosted`): unit
    queries and keys,
    the inner loss's affine near the identity, a learning rate below a tenth (Titans': its rate, forgetting a
    sigmoid's below one half and momentum one's above; TTT's: a rate a token), entering states (Titans'
    memory and momentum, TTT's memory and bias; zero at an even seed, so its first mini-batch's readouts are
    constant rows), and the cotangents of the output and both final states."""
    def at(seed):
        normal = np.random.default_rng([1449 if form == 'titans' else 1448, seed]).standard_normal
        gates = (ROWS, length, HEADS)
        q, k = (unit(normal((ROWS, length, HEADS, WIDTH))) for _ in range(2))
        v = normal((ROWS, length, HEADS, WIDTH))
        weight, bias = 1.0 + 0.1 * normal((HEADS, WIDTH)), 0.1 * normal((HEADS, WIDTH))
        rates = (0.1 * sigmoid(normal(gates)),)
        shapes = ((ROWS, HEADS, WIDTH, WIDTH), (ROWS, HEADS, WIDTH if form == 'titans' else 1, WIDTH))
        if form == 'titans':
            rates += (sigmoid(normal(gates) - 3.0), sigmoid(normal(gates) + 2.0))
        states = tuple(hosted((0.1 if seed % 2 else 0.0) * normal(shape)) for shape in shapes)
        cotangent = (hosted(normal(v.shape), dtype), tuple(hosted(normal(s.shape)) for s in states))
        gated = (hosted(x) for x in (weight, bias, *rates))
        return (hosted(q, dtype), hosted(k, dtype), hosted(v, dtype), *gated, states, cotangent)
    return at


FORMS = {'titans': (titans, titans_by_token), 'ttt': (ttt_linear, ttt_by_token)}


@pytest.mark.parametrize('form', sorted(FORMS))
@pytest.mark.parametrize('dtype', [jnp.float32, jnp.bfloat16], ids=['fp32', 'bf16'])
def test_the_mini_batches_are_as_exact_as_the_recurrence_a_token_at_a_time(form, dtype):
    """The mini-batched memory's output, final states and the gradients of every operand, the inner loss's
    affine and both entering states on par with this file's token recurrence from float64 (check 1), each
    token's inner gradient at the memory entering its mini-batch, the last mini-batch part of one: Titans'
    memory and momentum, and TTT-Linear's memory and bias, each output read at its own rate and the state
    leaving at the mini-batch's last token's."""
    chunked, stepped = (jax.jit(with_gradients(functools.partial(fn, chunk=CHUNK))) for fn in FORMS[form])
    assert_as_exact(chunked, stepped, operands(form, dtype), f'{form}, {jnp.dtype(dtype).name}', seeds=SEEDS)


@pytest.mark.parametrize("form", ["titans", "ttt"])
def test_a_small_weight_over_a_large_root_reads_its_normal_output(form):
    """One token whose memory reads `[-2^32, 2^32]` under an epsilon of `2^100` and a norm weight of `2^-101`
    normalizes to `[-2^-18, 2^-18]` and reads `2^-119`, a normal float32, on either kernel: the weight is
    taken into the inverse root only where it and the root both pass one, so `2^-101 / 2^50` never rounds to
    zero first (79g's review)."""
    query = jnp.asarray([[[[1.0, 0.0]]]], jnp.float32)
    zeros = jnp.zeros_like(query)
    weight, bias = jnp.full((1, 2), 2.0**-101, jnp.float32), jnp.zeros((1, 2), jnp.float32)
    rate = jnp.zeros((1, 1, 1), jnp.float32)
    memory = jnp.asarray([[[[-(2.0**32), 2.0**32], [0.0, 0.0]]]], jnp.float32)
    if form == "titans":
        out, _ = titans(query, zeros, zeros, weight, bias, rate, rate, rate, (memory, jnp.zeros_like(memory)),
                        chunk=1, eps=2.0**100)
    else:
        out, _ = ttt_linear(query, zeros, zeros, weight, bias, rate, (memory, jnp.zeros((1, 1, 1, 2))),
                            chunk=1, scale=1.0, eps=2.0**100)
    assert np.asarray(out)[0, 0, 0, 1] == np.float32(2.0**-119)


def _pair(*rows):
    """`[1, len(rows), 1, len(rows[0])]` fp32 from `rows`."""
    return jnp.asarray(rows, jnp.float32).reshape(1, len(rows), 1, len(rows[0]))


@pytest.mark.parametrize('form', sorted(FORMS))
def test_a_live_or_later_overflowed_score_leaves_the_reads_finite(form):
    """Two-token fp32 mini-batches from zero states under an identity affine, unit scale, values their keys:
    queries and keys all `(2^70, 0)` (live scores 2^140) and the first query and second key alone so (a later
    score): every output finite and the token recurrence's (zero), no query meeting a key, where a score of
    2^140 met a zero update, `inf * 0`, NaN (train 1403's review; a head review of 94d6dee89)."""
    far, zero = (2.0 ** 70, 0.0), (0.0, 0.0)
    affine = (jnp.ones((1, 2)), jnp.zeros((1, 2)))
    rates = (jnp.full((1, 2, 1), 0.1),) + ((jnp.full((1, 2, 1), 0.5),) * 2 if form == 'titans' else ())
    settings = {'chunk': 2} | ({} if form == 'titans' else {'scale': 1.0})
    for query, key in ((_pair(far, far), _pair(far, far)), (_pair(far, zero), _pair(zero, far))):
        found, recurrent = (fn(query, key, key, *affine, *rates, **settings)[0] for fn in FORMS[form])
        assert np.isfinite(np.asarray(found)).all(), found
        np.testing.assert_array_equal(np.asarray(found), np.asarray(recurrent))


def test_titans_memory_forgotten_whole_reads_zero():
    """Titans under `alpha` 1 (the memory forgotten whole) from an entering memory of 2^70 at a query of
    `(2^70, 0)`, no key, value or momentum: its readout and final memory zero, so its output the query
    itself (the residual around it), the forgetting applied to the state before any read, where `0 * (q M)`
    with `q M` = 2^140 read NaN (train 1403's review)."""
    entering = jnp.zeros((1, 1, 2, 2)).at[0, 0, 0, 0].set(2.0 ** 70)
    zero = jnp.zeros((1, 1, 1, 2), jnp.float32)
    query = _pair((2.0 ** 70, 0.0))
    out, (memory, _) = titans(query, zero, zero, jnp.ones((1, 2)), jnp.zeros((1, 2)),
                              *(jnp.full((1, 1, 1), x) for x in (0.1, 1.0, 0.5)),
                              state=(entering, jnp.zeros_like(entering)), chunk=1)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(query))
    np.testing.assert_array_equal(np.asarray(memory), np.zeros((1, 1, 2, 2), np.float32))


def test_ttts_padded_token_leaves_a_real_ones_output_and_state():
    """TTT-Linear over one real token in a mini-batch of two, its entering bias `[-A, -A, -A, 15 2^124]` (`A`
    2^127) and its memory's first row the bias negated, a unit query, key and value `e0`, zero affine bias:
    the real token's readout zero, its update none, its output its query (the residual around it) and the
    state leaving as it entered, the padded token's readout (the bias itself) zero before the LayerNorm sees
    it, where its overflowed variance's `0 * inf` reached the real token's output and the bias (train 1403's
    review)."""
    a = 2.0 ** 127
    offset = jnp.asarray([-a, -a, -a, 15 * 2.0 ** 124], jnp.float32).reshape(1, 1, 1, 4)
    memory = jnp.zeros((1, 1, 4, 4), jnp.float32).at[0, 0, 0].set(-offset[0, 0, 0])
    unit_e0 = jnp.zeros((1, 1, 1, 4), jnp.float32).at[..., 0].set(1.0)
    affine = (jnp.ones((1, 4)), jnp.zeros((1, 4)))
    out, (left, left_offset) = ttt_linear(unit_e0, unit_e0, unit_e0, *affine, jnp.full((1, 1, 1), 0.1),
                                          state=(memory, offset), chunk=2, scale=1.0)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(unit_e0))
    np.testing.assert_array_equal(np.asarray(left), np.asarray(memory))
    np.testing.assert_array_equal(np.asarray(left_offset), np.asarray(offset))


def test_titans_rate_meets_its_key_before_an_inner_gradient_near_the_largest():
    """Titans over one fp32 token, width 2, a zero query and entering state, its key and value `(1/4, 0)`,
    `theta` 3/4, no forgetting or momentum, `eps` 1, weights `2^66` and biases `(3 2^60, -3 2^60)`, its inner
    gradient `(3 2^126, -3 2^126)`: its momentum and memory `-(3/8, 0)` outer that, `(-9 2^123, 9 2^123)`
    in the first row and zero in the second, as the token recurrence's `2 theta k u`, where the rate weighed
    onto the gradient first overflowed and the second row's zero key wrote NaN (train 1430's review)."""
    k = jnp.asarray([0.25, 0.0], jnp.float32).reshape(1, 1, 1, 2)
    gates = tuple(jnp.full((1, 1, 1), x, jnp.float32) for x in (0.75, 0.0, 0.0))
    affine = (jnp.full((1, 2), 2.0 ** 66, jnp.float32), jnp.asarray([[3 * 2.0 ** 60, -3 * 2.0 ** 60]]))
    _, (memory, momentum) = titans(jnp.zeros_like(k), k, k, *affine, *gates, chunk=1, eps=1.0)
    expected = np.zeros((1, 1, 2, 2), np.float32)
    expected[0, 0, 0] = [-9 * 2.0 ** 123, 9 * 2.0 ** 123]
    for found in (memory, momentum):
        np.testing.assert_array_equal(np.asarray(found), expected)


def test_titans_inner_gradient_at_a_small_eps_is_the_token_recurrences():
    """Titans over one fp32 token, width 2, a zero query and entering state, its key `(1, 0)` and value `(0,
    1)`, a unit weight and zero bias, `theta` 1/2, no forgetting or momentum, `eps` 2^-100: its memory's and
    momentum's first row `(-2^50, 2^50)`, the LayerNorm's pullback at a zero readout `(1, -1) / sqrt(eps)`
    as the token recurrence's, where `rsqrt`'s derivative passed the range first (`rsqrt(eps) / eps`,
    2^150) and its product with the zero readout was NaN (a head review)."""
    k = jnp.asarray([1.0, 0.0], jnp.float32).reshape(1, 1, 1, 2)
    v = jnp.asarray([0.0, 1.0], jnp.float32).reshape(1, 1, 1, 2)
    gates = tuple(jnp.full((1, 1, 1), x, jnp.float32) for x in (0.5, 0.0, 0.0))
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))
    _, (memory, momentum) = titans(jnp.zeros_like(k), k, v, *affine, *gates, chunk=1, eps=2.0 ** -100)
    expected = np.zeros((1, 1, 2, 2), np.float32)
    expected[0, 0, 0] = [-(2.0 ** 50), 2.0 ** 50]
    for found in (memory, momentum):
        np.testing.assert_array_equal(np.asarray(found), expected)


def test_titans_rate_meets_its_key_before_a_zero_gradient_beside_a_key_near_the_largest():
    """Titans over one fp32 token, width 2, its key and value `(2^127, 0)`, `theta` 1, no forgetting or
    momentum, a unit weight, zero bias and state, `eps` 1: its memory and momentum zero, the LayerNorm's
    reconstruction exact (its inner gradient zero), the rate times the key `2^127` and the 2 after the
    product, where `2 theta k` overflowed and its zero gradient wrote NaN (train 1455's review)."""
    k = jnp.asarray([2.0 ** 127, 0.0], jnp.float32).reshape(1, 1, 1, 2)
    gates = tuple(jnp.full((1, 1, 1), x, jnp.float32) for x in (1.0, 0.0, 0.0))
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))
    _, (memory, momentum) = titans(jnp.zeros_like(k), k, k, *affine, *gates, chunk=1, eps=1.0)
    for found in (memory, momentum):
        np.testing.assert_array_equal(np.asarray(found), np.zeros((1, 1, 2, 2), np.float32))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('form', sorted(FORMS))
def test_queries_alone_split_in_a_checked_shard_map_leave_the_states_replicated(form):
    """A mini-batched memory in a checked `shard_map` over two devices, every operand replicated but its
    queries, each device's own (`q` and `2 q`): its final states replicated (`out_specs` `P()`), those of one
    query on both devices exactly, no state reading a query, where the queries' padding mask typed the states
    split (train 1455's review). Its values are the oracle test's."""
    *given, _ = operands(form, jnp.float32)(1)
    (q, k, v), affine, gates, states = tuple(given[:3]), tuple(given[3:5]), tuple(given[5:-1]), given[-1]
    call = functools.partial(FORMS[form][0], chunk=CHUNK)

    def local(queries):
        return call(queries[0], k, v, *affine, *gates, state=states)[1]

    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))
    mapped = jax.shard_map(local, mesh=mesh, in_specs=P('data'), out_specs=P(), check_vma=True)
    found = jax.jit(mapped)(jnp.stack([q, 2 * q]))
    # The same program with one query on both devices: its states the split call's, bit for bit.
    expected = jax.jit(mapped)(jnp.stack([q, q]))
    for got, want in zip(jax.tree.leaves(found), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_titans_rates_product_pulls_a_cotangent_near_the_largest_back_in_range():
    """The gradient by the value of `2^127` times the first entry of Titans' final memory over one fp32 token,
    its key and value `(1/4, 0)`, `theta` 1, no forgetting or momentum, a unit weight, zero bias and state,
    `eps` 1: `(2^125, -2^125)` exactly, the write `2 theta k u` one product whose transpose meets the rated
    key `1/2` before any doubling, where the cotangent doubled first overflowed (a head review)."""
    k = jnp.asarray([0.25, 0.0], jnp.float32).reshape(1, 1, 1, 2)
    gates = tuple(jnp.full((1, 1, 1), x, jnp.float32) for x in (1.0, 0.0, 0.0))
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))

    def first(v):
        _, (memory, _) = titans(jnp.zeros_like(k), k, v, *affine, *gates, chunk=1, eps=1.0)
        return 2.0 ** 127 * memory[0, 0, 0, 0]

    found = jax.grad(first)(k)
    np.testing.assert_array_equal(np.asarray(found).reshape(-1), [2.0 ** 125, -(2.0 ** 125)])


@pytest.mark.mesh(devices=2)
def test_titans_replicated_key_beside_split_rates_takes_both_devices_gradients():
    """The gradient by a replicated key `(1, 0)` of the two devices' first memory entries summed, Titans over
    one fp32 token in a checked `shard_map`, its rate `1/2` on one device and `1` on the other, its value `(0,
    1)`, a zero query, state and bias, a unit weight, no forgetting or momentum, `eps` 1: `(-4.5, 1.5)`
    exactly, each device's `theta (-3, 1)` summed, the write's transpose summed over the axis its key does not
    vary over, where it returned a split cotangent to the replicated key (a head review)."""
    v = jnp.asarray([0.0, 1.0], jnp.float32).reshape(1, 1, 1, 2)
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))
    zero = jnp.zeros((1, 1, 1), jnp.float32)
    rates = jnp.asarray([0.5, 1.0], jnp.float32).reshape(2, 1, 1, 1)
    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))

    def total(k):
        def local(theta):
            _, (memory, _) = titans(jnp.zeros_like(k), k, v, *affine, theta[0], zero, zero, chunk=1, eps=1.0)
            return jax.lax.psum(memory[0, 0, 0, 0], 'data')
        return jax.shard_map(local, mesh=mesh, in_specs=P('data'), out_specs=P(), check_vma=True)(rates)

    found = jax.jit(jax.grad(total))(jnp.asarray([1.0, 0.0], jnp.float32).reshape(1, 1, 1, 2))
    np.testing.assert_array_equal(np.asarray(found).reshape(-1), [-4.5, 1.5])


def test_titans_rate_near_the_largest_beside_a_zero_gradient_writes_nothing():
    """Titans over one fp32 token, width 2, its key and value `(1/4, 0)`, `theta` 2^127, no forgetting or
    momentum, a unit weight, zero bias and state, `eps` 1: its memory and momentum zero, the LayerNorm's
    reconstruction exact (its inner gradient zero), the 2 one factor of the write's one product, where the
    rate doubled first overflowed and its zero gradient wrote NaN (train 1461's review)."""
    k = jnp.asarray([0.25, 0.0], jnp.float32).reshape(1, 1, 1, 2)
    gates = tuple(jnp.full((1, 1, 1), x, jnp.float32) for x in (2.0 ** 127, 0.0, 0.0))
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))
    _, (memory, momentum) = titans(jnp.zeros_like(k), k, k, *affine, *gates, chunk=1, eps=1.0)
    for found in (memory, momentum):
        np.testing.assert_array_equal(np.asarray(found), np.zeros((1, 1, 2, 2), np.float32))


def test_ttts_rate_meets_its_keys_before_their_updates_sum():
    """TTT-Linear over two fp32 tokens of one mini-batch, width 2, a zero query, value and entering state, a
    unit weight and zero bias, `eps` 1, its keys `(2^70, 0)` and zero, both rates `2^-20`: its final memory's
    first row `(-2^119, 2^119)` and bias `(-2^49, 2^49)` exactly, the first token's update `(2^69, -2^69)`
    rated as it meets its key, where its unrated product `2^139` overflowed (train 1470's review)."""
    keys = _pair((2.0 ** 70, 0.0), (0.0, 0.0))
    zeros = jnp.zeros_like(keys)
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))
    _, (memory, offset) = ttt_linear(zeros, keys, zeros, *affine, jnp.full((1, 2, 1), 2.0 ** -20), chunk=2,
                                     eps=1.0)
    np.testing.assert_array_equal(np.asarray(memory), [[[[-(2.0 ** 119), 2.0 ** 119], [0.0, 0.0]]]])
    np.testing.assert_array_equal(np.asarray(offset), [[[[-(2.0 ** 49), 2.0 ** 49]]]])


def test_a_later_tokens_overflowing_update_leaves_an_earlier_read_as_it_is():
    """TTT-Linear over two fp32 tokens of one mini-batch, width 2, a zero query, key and entering state, the
    second token's value `(2^127, 0)`, unit rates, an affine weight of 4 and zero bias, `eps` 1: the first
    token's output zero, read from the state its own step leaves, the second token's non-finite update (its
    LayerNorm pullback's seed `-2^127 4`) none of it, where a prefix holding it behind a zero factor was NaN
    (a head review)."""
    zeros = _pair((0.0, 0.0), (0.0, 0.0))
    affine = (jnp.full((1, 2), 4.0, jnp.float32), jnp.zeros((1, 2), jnp.float32))
    out, _ = ttt_linear(zeros, zeros, _pair((0.0, 0.0), (2.0 ** 127, 0.0)), *affine, jnp.ones((1, 2, 1)),
                        chunk=2, eps=1.0)
    np.testing.assert_array_equal(np.asarray(out)[0, 0], np.zeros((1, 2), np.float32))


def absent_tail(memory: str):
    """Titans' or TTT-Linear's fp32 call over five tokens of two heads in mini-batches of two, its last two
    absent (`valid`) and holding `2^120` in every operand, the inner loss's affine bias nonzero: `(run, the
    call's operands with the absent tokens', its real tokens' operands alone, valid)`."""
    rng = np.random.default_rng(1448)

    def normal(*shape):
        return jnp.asarray(rng.standard_normal(shape) / 4, jnp.float32)

    q, k, v = (normal(1, 5, 2, 4) for _ in range(3))
    gates = [jnp.asarray(rng.uniform(0.05, 0.3, (1, 5, 2)), jnp.float32)
             for _ in range(3 if memory == 'titans' else 1)]
    affine = (1 + normal(2, 4), normal(2, 4))

    def junk(x):
        return x.at[:, 3:].set(2.0 ** 120)

    whole = (*map(junk, (q, k, v)), *affine, *map(junk, gates))
    alone = (q[:, :3], k[:, :3], v[:, :3], *affine, *(gate[:, :3] for gate in gates))
    run = functools.partial(titans if memory == 'titans' else ttt_linear, chunk=2)
    return run, whole, alone, jnp.asarray([[True, True, True, False, False]])


@pytest.mark.parametrize('memory', ['titans', 'ttt'])
def test_a_calls_absent_tail_leaves_it_the_call_on_its_real_tokens(memory):
    """A call over five tokens, its last two absent and holding `2^120` (`absent_tail`): its outputs at its
    real tokens and its final state bit for bit the call over its three real tokens alone, an absent token's
    operands zeroed before any product (an in-context memory's compacted rows' tails, rows 1448/1449's
    consumer)."""
    run, whole, alone, valid = absent_tail(memory)
    found, found_state = run(*whole, valid=valid)
    expected, expected_state = run(*alone)
    np.testing.assert_array_equal(np.asarray(found)[:, :3], np.asarray(expected))
    for state, kept in zip(found_state, expected_state, strict=True):
        np.testing.assert_array_equal(np.asarray(state), np.asarray(kept))


def absent_outputs_pull_back_nothing(memory: str, valid, **options) -> None:
    """`absent_tail`'s call under the token mask `valid` `[1, 5]` and `options`: its outputs at its absent
    tokens zero, and a cotangent on them alone pulls nothing back to any operand."""
    run, whole, _, _ = absent_tail(memory)
    (out, state), pullback = jax.vjp(lambda *operands: run(*operands, valid=valid, **options), *whole)
    absent = ~np.asarray(valid)[..., None, None]
    np.testing.assert_array_equal(np.where(absent, np.asarray(out), 0.0), 0.0)
    cotangent = jnp.where(absent, jnp.ones_like(out), jnp.zeros_like(out))
    for gradient in jax.tree.leaves(pullback((cotangent, jax.tree.map(jnp.zeros_like, state)))):
        np.testing.assert_array_equal(np.asarray(gradient), 0.0)


@pytest.mark.parametrize('memory', ['titans', 'ttt'])
def test_an_absent_tokens_output_is_zero_and_pulls_back_nothing(memory):
    """A call over five tokens, its last two absent (`absent_tail`), the inner loss's affine bias nonzero:
    its outputs there zero, and a cotangent on them alone pulls nothing back to any operand, where each output
    the affine's bias (its zero readout's LayerNorm) and pulled its cotangent back to the bias (the 2026-11-28
    audit's C5, row 14239)."""
    absent_outputs_pull_back_nothing(memory, absent_tail(memory)[3])


@pytest.mark.parametrize('eps', [0.0, -0.75], ids=['no epsilon', 'a negative epsilon'])
@pytest.mark.parametrize('memory', ['titans', 'ttt'])
def test_an_absent_call_at_any_epsilon_outputs_zero_and_pulls_back_nothing(memory, eps):
    """A call over five tokens every one absent, the inner loss's affine bias nonzero, its LayerNorm's epsilon
    zero or below (a layer's own, taken as given): its outputs zero, and a cotangent on each pulls nothing
    back to any operand, its absent rows' roots one (`recurrence_inner.layer_normed`'s `live`), where a zero
    row's `0 / 0` or a negative epsilon's root met its zero cotangent as NaN (the head review of row 14239's
    fix)."""
    absent_outputs_pull_back_nothing(memory, jnp.zeros((1, 5), bool), eps=eps)


def test_titans_steps_below_its_memorys_last_place_are_kept_as_its_general_path_keeps_them():
    """Titans' form over four tokens of one mini-batch that write nothing (a rate of zero), under a momentum
    of one and nothing forgotten, its entering memory `2^25` at an entry and its momentum `-0.98` there: each
    token steps the memory by the momentum, and the four steps walked apart from the entering memory
    (`recurrence_inner.momentum_walk`, the in-context memory's general path's walk) leave `2^25 - 4`, the
    recurrence's `2^25 - 3.92` rounded once, where a step a token rounded each into the memory and left it
    `2^25` (row 14199, 79g's review)."""
    memory = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0, 0].set(2.0 ** 25)
    momentum = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0, 0].set(-0.98)
    zero, gate = jnp.zeros((1, 4, 1, 2), jnp.float32), jnp.zeros((1, 4, 1), jnp.float32)
    _, (final, moved) = titans(zero, zero, zero, jnp.ones((1, 2)), jnp.zeros((1, 2)), gate, gate, gate + 1.0,
                               state=(memory, momentum), chunk=4)
    assert float(final[0, 0, 0, 0]) == 2.0 ** 25 - 4, final[0, 0]
    assert float(moved[0, 0, 0, 0]) == float(np.float32(-0.98)), moved[0, 0]


def test_titans_write_coefficient_is_one_factor_of_its_product():
    """Titans' write at `coefficient` 1 and its rate `theta` is bit for bit its write at the default 2 and
    half the rate (an in-context memory's half-squared loss), each one factor of the write's exact
    product."""
    query, key, value, weight, bias, theta, alpha, eta, state, _ = operands('titans', jnp.float32)(0)
    run = functools.partial(titans, query, key, value, weight, bias, chunk=CHUNK, state=state)
    halved = run(theta / 2, alpha, eta)
    unit = run(theta, alpha, eta, coefficient=1.0)
    for found, expected in zip(jax.tree.leaves(unit), jax.tree.leaves(halved), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


@pytest.mark.parametrize('form', sorted(FORMS))
def test_the_mini_batches_recomputed_under_the_rung_are_as_exact(form):
    """Under the rung recomputing the memory's chunks (`residuals.memory_chunks`: laid out again from the
    call's operands and each recomputed from the states its mini-batch entered with, row 14639), the
    mini-batched memory's output, final states and the gradients of every operand, the entering states'
    included, the last mini-batch part of one, are on par with this file's token recurrence from float64
    (check 1)."""
    from dew.nn.residuals import MEMORY_RESIDUALS, recomputing

    def recomputed(*arguments):
        with recomputing((MEMORY_RESIDUALS[1],)):
            return with_gradients(functools.partial(FORMS[form][0], chunk=CHUNK))(*arguments)

    stepped = jax.jit(with_gradients(functools.partial(FORMS[form][1], chunk=CHUNK)))
    assert_as_exact(jax.jit(recomputed), stepped, operands(form, jnp.float32), f'{form} recomputed',
                    seeds=SEEDS)


@pytest.mark.parametrize('form', sorted(FORMS))
def test_a_memorys_mini_batches_are_recomputed_where_the_rung_recomputes_the_chunks(form):
    """Each mini-batched memory's residuals for its gradient (`jax.ad_checkpoint.saved_residuals`) fewer bytes
    where the run's rung recomputes the memory's chunks (`residuals.memory_chunks`, as `dew.nn.memory`'s),
    each mini-batch recomputed from the state it entered with (XLA fuses the recomputation its own way, so
    its gradients round apart from the stored run's)."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax._src.core import ShapedArray

    from dew.nn.residuals import MEMORY_RESIDUALS, recomputing

    *given, states, _ = operands(form, jnp.float32)(1)
    memory = functools.partial(FORMS[form][0], chunk=CHUNK)

    def total(*arguments):
        return sum(jnp.sum(x) for x in jax.tree.leaves(memory(*arguments)))

    def saved():
        found = 0
        for aval, _ in saved_residuals(total, *given, states):
            assert isinstance(aval, ShapedArray), aval
            found += aval.size * aval.dtype.itemsize
        return found

    stored_bytes = saved()
    with recomputing((MEMORY_RESIDUALS[1],)):
        recomputed_bytes = saved()
    assert recomputed_bytes < stored_bytes, (recomputed_bytes, stored_bytes)


def _recomputed_bytes(form: str, length: int, chunk: int, retained=None) -> int:
    """The bytes the gradient of `form`'s memory over `length` tokens at mini-batch `chunk` saves past its
    arguments (`model_support.saved_past_arguments`) where the run's rung recomputes the memory's chunks
    (`residuals.memory_chunks`); with `retained`, a function of the queries whose value is added to the
    loss, its own residuals too (a full activation the witness must see)."""
    from model_support import saved_past_arguments

    from dew.nn.residuals import MEMORY_RESIDUALS, recomputing

    *given, states, _ = operands(form, jnp.float32, length)(1)
    memory = functools.partial(FORMS[form][0], chunk=chunk)

    def total(*arguments):
        extra = 0.0 if retained is None else jnp.sum(retained(arguments[0]))
        return sum(jnp.sum(x) for x in jax.tree.leaves(memory(*arguments))) + extra

    with recomputing((MEMORY_RESIDUALS[1],)):
        return sum(aval.size * aval.dtype.itemsize for aval in saved_past_arguments(total, *given, states))


ONE_ACTIVATION = ROWS * LENGTH * HEADS * WIDTH * 2
"""The bytes one activation of the memory's width over the shorter call's real tokens adds as its length
doubles, `[rows, tokens, heads, width]` at two bytes an element, the narrowest a residual is kept in."""


def _scans(jaxpr, chunks: int) -> list[bool]:
    """Walks over all mini-batches, including those enclosed in remat. The CPU's fixed-size
    arithmetic maps over the triangular product edges are not walks over the sequence."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive is jax.lax.scan_p and eqn.params['length'] == chunks:
            found.append(eqn.params['reverse'])
        for value in eqn.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(item, 'jaxpr', item)
                if hasattr(inner, 'eqns'):
                    found += _scans(inner, chunks)
    return found


@pytest.mark.parametrize('form', sorted(FORMS))
def test_a_memorys_recomputed_pullback_replays_no_forward_scan(form):
    """Where the run's rung recomputes the memory's chunks (`residuals.memory_chunks`), its pullback walks
    the mini-batches once, in reverse, each recomputed from the carry the forward kept: no forward scan
    replays them to make those carries again (row 14639: the layout and scan one recompute region without
    each chunk's own recompute replayed it, three scans in the step, its compiled temporaries 6 to 13
    times)."""
    from dew.nn.residuals import MEMORY_RESIDUALS, recomputing

    # Seven mini-batches (the last padded), distinct from the fixed CPU triangular map arities
    # and the token chunk length. A remat which replays the chunk scan still has exactly length 7.
    length = 7 * CHUNK - 1
    *given, states, _ = operands(form, jnp.float32, length)(1)
    memory = functools.partial(FORMS[form][0], chunk=CHUNK)

    def total(*arguments):
        return sum(jnp.sum(x) for x in jax.tree.leaves(memory(*arguments)))

    with recomputing((MEMORY_RESIDUALS[1],)):
        pullback = jax.vjp(total, *given, states)[1]
        scans = _scans(jax.make_jaxpr(pullback)(1.0).jaxpr, chunks=(length + CHUNK - 1) // CHUNK)
    assert scans == [True], scans


@pytest.mark.parametrize('form', sorted(FORMS))
def test_a_memorys_readout_is_recomputed_with_its_chunks(form):
    """Where the run's rung recomputes the memory's chunks (`residuals.memory_chunks`), what its gradient
    saves past its arguments is its chunk boundaries' states, not an activation over its tokens: at the same
    number of mini-batches (three, the last padded), each twice as long, the saved bytes grow by less than one
    activation of the memory's width over the shorter call's tokens (`ONE_ACTIVATION`), whatever its shape
    (padded, `[chunks, C]`, any spelling), where boundary states stay the same and each per-token scalar grows
    by a width's fraction of it; with one such bf16 activation kept beside the memory (a nonlinear term of its
    queries), the same growth reaches the bound. The readout is formed in each mini-batch's step and
    recomputed with it (train 1498's review: formed after the walk, its normalized readouts and roots over
    the call's tokens were kept for the backward; row 14639: the shape-spelled witness before this let a
    padded or `[N, C]` readout through, and the scan kept the chunk-laid copies of the queries, keys and
    values, 39360 bytes of a Titans call's growth here)."""
    assert LENGTH % CHUNK

    def growth(retained=None):
        shorter, longer = (_recomputed_bytes(form, scale * LENGTH, scale * CHUNK, retained)
                           for scale in (1, 2))
        return longer - shorter

    def kept(query):
        return jnp.sin(query.astype(jnp.bfloat16))

    alone, beside = growth(), growth(kept)
    assert alone < ONE_ACTIVATION <= beside, (alone, beside)



def test_a_memorys_residual_survives_an_affine_its_bias_cancels():
    """Titans over one fp32 token, its query `e0` reading a memory whose first row is `(1, -1)` (its readout
    `(1, -1)`, normed to itself at `eps` 2^-30), no key, value or rates, an affine weight of 2^25 and bias
    `(-2^25, 2^25)`: its output `e0` exactly, the affine whole before the query's residual
    (`ResidualMemory`'s `q + (LN w + c)`), where `(q + LN w) + c` lost the query to the bias's cancellation (a
    head review)."""
    query = _pair((1.0, 0.0))
    zero = jnp.zeros_like(query)
    entering = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0].set(jnp.asarray([1.0, -1.0]))
    # Past fp32's 24 bits from the query's 1, within the inner gradient's range (its error times the weight).
    large = 2.0 ** 25
    affine = (jnp.full((1, 2), large, jnp.float32), jnp.asarray([[-large, large]], jnp.float32))
    out, _ = titans(query, zero, zero, *affine, *(jnp.zeros((1, 1, 1)) for _ in range(3)),
                    state=(entering, jnp.zeros_like(entering)), chunk=1, eps=2.0 ** -30)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(query))


def test_a_ttt_tokens_absent_slot_leaves_its_live_gradients_the_one_slot_calls():
    """TTT-Linear over two tokens, the second absent (`valid`) with an infinite query, beside the entering
    bias `[-A, -A, -A, 15 2^124]` (`A` 2^127) of `test_ttts_padded_token_leaves_a_real_ones_output_and_state`:
    the live output's gradients by the entering states and the query scale finite and the one-slot call's bit
    for bit, the absent query zeroed before its scale and its readout (the bias kept) zeroed before the
    LayerNorm, where either met its zero cotangent as NaN (a head review)."""
    a = 2.0 ** 127
    offset = jnp.asarray([-a, -a, -a, 15 * 2.0 ** 124], jnp.float32).reshape(1, 1, 1, 4)
    memory = jnp.zeros((1, 1, 4, 4), jnp.float32).at[0, 0, 0].set(-offset[0, 0, 0])
    unit_e0 = jnp.zeros((1, 1, 1, 4), jnp.float32).at[..., 0].set(1.0)
    affine = (jnp.ones((1, 4)), jnp.zeros((1, 4)))

    def live(memory, offset, scale, query, key, value, rate, valid):
        out, _ = ttt_linear(query, key, value, *affine, rate, state=(memory, offset), chunk=2, scale=scale,
                            valid=valid)
        return jnp.sum(out[:, :1])

    two = (jnp.concatenate([unit_e0, jnp.full_like(unit_e0, np.inf)], axis=1),
           *(jnp.concatenate([unit_e0, unit_e0], axis=1) for _ in range(2)), jnp.full((1, 2, 1), 0.1),
           jnp.asarray([[True, False]]))
    one = (unit_e0, unit_e0, unit_e0, jnp.full((1, 1, 1), 0.1), None)
    gradient = jax.jit(jax.grad(live, argnums=(0, 1, 2)))
    found = gradient(memory, offset, jnp.float32(1.0), *two)
    expected = gradient(memory, offset, jnp.float32(1.0), *one)
    for leaf, alone in zip(found, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(alone))


def test_ttts_inner_error_keeps_a_residual_its_target_would_round_away():
    """TTT-Linear over one fp32 token, its entering state zero, the inner loss's affine weight one and bias
    `(-2^100, 0)`, `eps` 1, its key `(2^100, 1)`, value `(1, 1)` and rate 2^-100: its memory's first row
    `(1/2, -1/2)` exactly, the error `(k + (LN(k W) w + c)) - v` the memory's own (`(-1, 0)`), where against
    `v - k` the target rounded to `(-2^100, 0)` and erased the update (a head review)."""
    key, value = _pair((2.0 ** 100, 1.0)), _pair((1.0, 1.0))
    affine = (jnp.ones((1, 2), jnp.float32), jnp.asarray([[-(2.0 ** 100), 0.0]], jnp.float32))
    _, (memory, _) = ttt_linear(jnp.zeros_like(key), key, value, *affine, jnp.full((1, 1, 1), 2.0 ** -100),
                                chunk=1, scale=1.0, eps=1.0)
    np.testing.assert_array_equal(np.asarray(memory)[0, 0, 0], np.asarray([0.5, -0.5], np.float32))


def test_titans_partial_mini_batch_leaves_the_state_its_last_token_does():
    """Titans over one token in a mini-batch of two, its key, value and affine bias zero (no write), its
    momentum entering zero, under `alpha` 1/2: its memory leaving half the entering one and its momentum
    zero, mini-batched and a token at a time alike, its padded token changing nothing (fla's reference,
    giving that slot the real token's gates, keeps a quarter; `recurrence_inner.Titans`)."""
    entering = jnp.asarray([[1.0, 2.0], [3.0, 4.0]]).reshape(1, 1, 2, 2)
    zero = jnp.zeros((1, 1, 1, 2), jnp.float32)
    gates = (jnp.full((1, 1, 1), 0.3), jnp.full((1, 1, 1), 0.5), jnp.full((1, 1, 1), 0.5))
    for fn in FORMS['titans']:
        _, (memory, momentum) = fn(zero, zero, zero, jnp.ones((1, 2)), jnp.zeros((1, 2)), *gates,
                                   state=(entering, jnp.zeros_like(entering)), chunk=2)
        np.testing.assert_array_equal(np.asarray(memory), np.asarray(entering) / 2)
        np.testing.assert_array_equal(np.asarray(momentum), np.zeros((1, 1, 2, 2), np.float32))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('replicated', [(), ('query',)], ids=['every token split', 'the query replicated'])
@pytest.mark.parametrize('form', sorted(FORMS))
def test_the_mini_batches_run_on_an_explicit_mesh_split_by_rows(form, replicated):
    """Each form under `jit` over two devices of an Explicit mesh, its rows split across them (every token's,
    or the keys', values' and rates' with the query replicated), its entering states implicit (zeros; `[B, T,
    H, D]` `[2, 2, 1, 2]`, chunk 2): its outputs split by rows, and they, its final states and every operand's
    gradient finite, its operands and scans' seeds placed alike, the keys' rows and heads first
    (`recurrence_inner.placed_alike`), where a replicated zero seed, or a replicated query, beside batch-split
    keys was refused (train 1409's review and a head review)."""
    from jax.sharding import AxisType, NamedSharding

    rng = np.random.default_rng([1409, 1])
    q, k = (unit(rng.standard_normal((2, 2, 1, 2))) for _ in range(2))
    v = rng.standard_normal((2, 2, 1, 2))
    gates = (0.1 * sigmoid(rng.standard_normal((2, 2, 1))),) + (
        (sigmoid(rng.standard_normal((2, 2, 1))), sigmoid(rng.standard_normal((2, 2, 1)))) if form == 'titans'
        else ())
    mesh = jax.make_mesh((2,), ('data',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    rows, whole = NamedSharding(mesh, P('data')), NamedSharding(mesh, P())
    fn = functools.partial(FORMS[form][0], chunk=2)

    def total(tokens, gates, affine):
        out, state = fn(*tokens, *affine, *gates)
        return jnp.sum(out) + sum(jnp.sum(x) for x in state)

    with jax.set_mesh(mesh):
        tokens = [jax.device_put(hosted(x), whole if name in replicated else rows)
                  for name, x in zip(('query', 'key', 'value'), (q, k, v), strict=True)]
        gates = [jax.device_put(hosted(x), rows) for x in gates]
        affine = [jax.device_put(hosted(x), whole) for x in (np.ones((1, 2)), np.zeros((1, 2)))]
        out, state = jax.jit(fn)(*tokens, *affine, *gates)
        gradients = jax.jit(jax.grad(total, argnums=(0, 1, 2)))(tokens, gates, affine)
    assert out.sharding.spec[0] == 'data', out.sharding
    assert all(np.isfinite(np.asarray(x)).all() for x in (out, *state, *jax.tree.leaves(gradients)))


@pytest.mark.mesh(devices=2)
def test_ttt_runs_in_a_checked_shard_map_with_its_scale_alone_varying():
    """TTT-Linear in a checked `shard_map` over two devices, every operand replicated and its query scale
    alone each device's own (1/4 and 1/2): its outputs finite, and its final states replicated (`out_specs`
    `P()`), those of one scale on both devices exactly, the scale reading no state (train 1455's review). Its
    values are the oracle test's."""
    *given, _ = operands('ttt', jnp.float32)(1)
    tokens, affine, gates, states = tuple(given[:3]), tuple(given[3:5]), tuple(given[5:-1]), given[-1]

    def local(scale):
        out, state = ttt_linear(*tokens, *affine, *gates, state=states, chunk=CHUNK, scale=scale[0])
        return out[None], state

    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))
    mapped = jax.shard_map(local, mesh=mesh, in_specs=P('data'), out_specs=(P('data'), P()), check_vma=True)
    out, found = jax.jit(mapped)(jnp.asarray([0.25, 0.5], jnp.float32))
    # The same program with one scale on both devices: its states the split call's, bit for bit.
    _, expected = jax.jit(mapped)(jnp.asarray([0.25, 0.25], jnp.float32))
    # Each device's readout the query's shape, in its dtype.
    assert (out.shape, out.dtype) == ((2, *jnp.shape(tokens[0])), jnp.result_type(tokens[0]))
    assert np.isfinite(np.asarray(out)).all()
    for got, want in zip(jax.tree.leaves(found), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('form', sorted(FORMS))
def test_the_mini_batches_run_on_an_explicit_mesh_with_the_affine_alone_split_by_heads(form):
    """Each form under `jit` over two devices of an Explicit mesh, two heads, the inner loss's affine alone
    split by heads across them (the tokens, rates and entering states replicated): its outputs and final
    states the unsplit call's shapes and dtypes and finite, its output placed by heads, every operand placed
    with the affine's heads (`recurrence_inner.placed_alike`), where replicated states beside the head-split
    writes the affine placed were refused (train 1430's review). Its values are the oracle test's (a
    head-split program's fusions round apart from the unsplit one's, a unit in the last place)."""
    from jax.sharding import AxisType, NamedSharding

    *given, _ = operands(form, jnp.float32)(1)
    tokens, affine, gates, states = tuple(given[:3]), tuple(given[3:5]), tuple(given[5:-1]), given[-1]
    fn = functools.partial(FORMS[form][0], chunk=CHUNK)
    expected = fn(*tokens, *affine, *gates, state=states)
    mesh = jax.make_mesh((2,), ('heads',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    whole, heads = NamedSharding(mesh, P()), NamedSharding(mesh, P('heads'))
    with jax.set_mesh(mesh):
        placed = [jax.device_put(x, whole) for x in (*tokens, *gates)]
        split = [jax.device_put(x, heads) for x in affine]
        found = jax.jit(fn)(*placed[:3], *split, *placed[3:], state=jax.device_put(states, whole))
    assert found[0].sharding.spec[2] == 'heads', found[0].sharding
    assert ([(x.shape, x.dtype) for x in jax.tree.leaves(found)]
            == [(x.shape, x.dtype) for x in jax.tree.leaves(expected)])
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(found))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('form', sorted(FORMS))
def test_the_mini_batches_are_as_exact_on_an_explicit_mesh_split_by_heads(form):
    """Each form under `jit` over two devices of an Explicit mesh, two heads, every operand split by heads
    across them (its tokens, rates, affine, entering states and cotangents): its output placed by heads, and
    its output, final states and every operand's gradient on par with the token recurrence from float64
    (check 1), as the unsplit call's are (the oracle test), where TTT on the chunked op repeated its key heads
    over as many value heads and the repeat refused a head-split axis (a head review), and its values were
    unchecked (train 1517's review)."""
    from jax.sharding import AxisType, NamedSharding

    mesh = jax.make_mesh((2,), ('heads',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    run = jax.jit(with_gradients(functools.partial(FORMS[form][0], chunk=CHUNK)))

    def split(x, axis: int):
        return jax.device_put(x, NamedSharding(mesh, P(*(None,) * axis, 'heads')))

    @as_given
    def heads_split(query, key, value, *rest):
        *gated, states, (d_out, d_states) = rest
        affine, gates = gated[:2], gated[2:]
        with jax.set_mesh(mesh):
            found = run(*(split(x, 2) for x in (query, key, value)), *(split(x, 0) for x in affine),
                        *(split(x, 2) for x in gates), tuple(split(x, 1) for x in states),
                        (split(d_out, 2), tuple(split(x, 1) for x in d_states)))
        # Its output (the call's first: its readout, then its final states), placed by heads.
        assert found[0][0].sharding.spec[2] == 'heads', found[0][0].sharding
        return jax.device_get(found)

    stepped = jax.jit(with_gradients(functools.partial(FORMS[form][1], chunk=CHUNK)))
    assert_as_exact(heads_split, stepped, operands(form, jnp.float32), f'{form}, split by heads', seeds=SEEDS)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('form', sorted(FORMS))
def test_a_memory_split_over_its_rows_is_as_exact_on_an_explicit_mesh(form):
    """Each form under `jit` over two devices of an Explicit mesh, its entering memory `[B, H, D, D]` alone
    split over its rows (a 16-wide memory's, eight each): its output, final states and every operand's
    gradient on par with the token recurrence from float64 (check 1), the memory's rows placed with the other
    leaf's (`placed_alike`), where TTT's form parted a packed state's rows and the partial slice was refused
    (the TTT re-queue's review)."""
    from jax.sharding import AxisType, NamedSharding

    mesh = jax.make_mesh((2,), ('rows',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    run = jax.jit(with_gradients(functools.partial(FORMS[form][0], chunk=CHUNK)))

    @as_given
    def rows_split(*given):
        *inputs, (memory, other), cotangent = given
        whole = NamedSharding(mesh, P())
        with jax.set_mesh(mesh):
            placed = [jax.device_put(x, whole) for x in inputs]
            state = (jax.device_put(memory, NamedSharding(mesh, P(None, None, 'rows'))),
                     jax.device_put(other, whole))
            return jax.device_get(run(*placed, state, jax.tree.map(lambda x: jax.device_put(x, whole),
                                                                     cotangent)))

    stepped = jax.jit(with_gradients(functools.partial(FORMS[form][1], chunk=CHUNK)))
    assert_as_exact(rows_split, stepped, operands(form, jnp.float32), f'{form}, its memory split by rows',
                    seeds=SEEDS)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('split', ['rows', 'rows, a replicated state', 'affine', 'a state leaf', 'the query',
                                   'the mask'])
@pytest.mark.parametrize('form', sorted(FORMS))
def test_the_mini_batches_run_in_a_checked_shard_map_whatever_varies(form, split):
    """Each form in a checked `shard_map` over two devices, each device's operands its own where they vary
    over the axis (its rows; its affine; its entering state's second leaf) and the same where they do not
    (the affine, the tokens and gates, the entering states, implicit zeros or replicated): every output and
    final state the device's call's shape and dtype and finite, and every operand's gradient finite, its
    scans' carries typed as every operand varies (`sharding.varying_like`), where an invariant carry was
    refused (train 1403's review), and one typed as the tokens and gates alone beside an affine or a state
    leaf that varies (a head review), or beside a token mask that varies alone (one device's tokens live, the
    other's absent: a head review). Its values are the oracle test's. An odd seed's, whose entering states are
    not zero (a zero leaf doubled is no leaf that varies)."""
    *given, _ = operands(form, jnp.float32)(1)
    tokens, affine, gates, states = tuple(given[:3]), tuple(given[3:5]), tuple(given[5:-1]), given[-1]

    def on(device):
        """The device's operands, `(tokens, affine, gates, state, valid)`."""
        if split.startswith('rows'):
            rows = slice(device, device + 1)
            state = None if split == 'rows' else tuple(s[:1] for s in states)
            return tuple(x[rows] for x in tokens), affine, tuple(x[rows] for x in gates), state, None
        if split == 'affine':
            return tokens, tuple(x * (1 + device) for x in affine), gates, None, None
        if split == 'the query':
            return (tokens[0] * (1 + device), *tokens[1:]), affine, gates, None, None
        if split == 'the mask':
            return tokens, affine, gates, None, np.full(jnp.shape(tokens[0])[:2], device == 0)
        return tokens, affine, gates, (states[0], states[1] * (1 + device)), None

    each = [on(device) for device in range(2)]
    leaves, structure = jax.tree.flatten(each[0])
    varies = [not np.array_equal(a, b) for a, b in zip(leaves, jax.tree.leaves(each[1]), strict=True)]
    args = [jnp.stack(pair) if vary else pair[0]
            for pair, vary in zip(zip(*(jax.tree.leaves(e) for e in each), strict=True), varies, strict=True)]

    def call(tokens, affine, gates, state, valid):
        return FORMS[form][0](*tokens, *affine, *gates, state=state, chunk=CHUNK, valid=valid)

    def local(*leaves):
        mine = [x[0] if vary else x for x, vary in zip(leaves, varies, strict=True)]
        return jax.tree.map(lambda x: x[None], call(*jax.tree.unflatten(structure, mine)))

    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))
    specs = tuple(P('data') if vary else P() for vary in varies)
    mapped = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=P('data'), check_vma=True)
    found = jax.jit(mapped)(*args)
    shapes = jax.eval_shape(call, *each[0])
    assert ([(x.shape, x.dtype) for x in jax.tree.leaves(found)]
            == [((2, *x.shape), x.dtype) for x in jax.tree.leaves(shapes)])
    if split == 'the mask':
        # The idle device's states leave as they entered (zeros).
        for state in jax.tree.leaves(found[1]):
            np.testing.assert_array_equal(np.asarray(state)[1], np.zeros(state.shape[1:], state.dtype))

    def total(*leaves):
        return sum(jnp.sum(x) for x in jax.tree.leaves(mapped(*leaves)))

    # Every float operand's gradient (a token mask has none).
    floats = tuple(index for index, x in enumerate(args) if jnp.issubdtype(jnp.result_type(x), jnp.inexact))
    gradients = jax.jit(jax.grad(total, argnums=floats))(*args)
    assert all(np.isfinite(np.asarray(x)).all() for x in (*jax.tree.leaves(found), *gradients))


def test_ttts_prefix_keeps_cancelling_large_and_small_steps_finite():
    """TTT-Linear over four fp32 tokens in one mini-batch: (1) bias steps `(-2^127, 0, 2^127, 2^127)` stay
    finite at `2^127` (never overflowing the adjacent `2^127` pair as pairwise fp32 grouping did, row 14200),
    (2) cancelling steps `(2^24, 0, 1, -2^24)` and `(2^24, 1, 0, -2^24)` keep `1`, and (3) four steps of
    `-0.98` into an entering bias of `2^25` leave `2^25 - 4`."""
    q = jnp.zeros((1, 4, 1, 2), jnp.float32)
    k = jnp.zeros_like(q)
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))
    eta = jnp.asarray([1.0, 0.0, 1.0, 1.0], jnp.float32).reshape(1, 4, 1)
    a = 2.0 ** 127
    v_large = _pair([-a, a], [0.0, 0.0], [a, -a], [a, -a])
    (_, (_, bias_large)), pull = jax.vjp(
        lambda val: ttt_linear(q, k, val, *affine, eta, chunk=4, eps=1.0), v_large)
    np.testing.assert_array_equal(np.asarray(bias_large).reshape(-1), [a, -a])
    (dv_large,) = pull((jnp.zeros_like(q), (jnp.zeros((1, 1, 2, 2), jnp.float32),
                                            jnp.asarray([[[[1.0, -1.0]]]], jnp.float32))))
    assert np.isfinite(np.asarray(dv_large)).all()
    np.testing.assert_array_equal(np.asarray(dv_large)[0, :, 0, 0], [1.0, 0.0, 1.0, 1.0])

    for v_small, e_small in (
        (_pair([2.0 ** 24, -(2.0 ** 24)], [0.0, 0.0], [1.0, -1.0], [-(2.0 ** 24), 2.0 ** 24]),
         jnp.asarray([1.0, 0.0, 1.0, 1.0], jnp.float32).reshape(1, 4, 1)),
        (_pair([2.0 ** 24, -(2.0 ** 24)], [1.0, -1.0], [0.0, 0.0], [-(2.0 ** 24), 2.0 ** 24]),
         jnp.asarray([1.0, 1.0, 0.0, 1.0], jnp.float32).reshape(1, 4, 1)),
    ):
        _, (_, bias_small) = ttt_linear(q, k, v_small, *affine, e_small, chunk=4, eps=1.0)
        np.testing.assert_array_equal(np.asarray(bias_small).reshape(-1), [1.0, -1.0])

    big = 2.0 ** 25
    offset = jnp.asarray([big, -big], jnp.float32).reshape(1, 1, 1, 2)
    memory = jnp.asarray([[-big, big], [0.0, 0.0]], jnp.float32).reshape(1, 1, 2, 2)
    k_e0 = jnp.broadcast_to(jnp.asarray([1.0, 0.0], jnp.float32), (1, 4, 1, 2))
    v_sub = jnp.broadcast_to(jnp.asarray([1.0 - 0.98, 0.98], jnp.float32), (1, 4, 1, 2))
    _, (_, bias_sub) = ttt_linear(q, k_e0, v_sub, *affine, jnp.ones((1, 4, 1), jnp.float32),
                                  state=(memory, offset), chunk=4, eps=1.0)
    assert float(bias_sub[0, 0, 0, 0]) == big - 4.0, bias_sub


def test_layer_normed_large_cotangent_and_folded_corners_stay_in_range():
    """`recurrence_inner.layer_normed` keeps both forward and pullback (and second-order `jvp` of `grad`)
    finite across every scale corner: a cotangent of `2^110` over centered `2^32` and root `2^50` at
    weight `2` yields `dw = 2^92` (row 14200, where folded `x (w / root)` overflowed `g x = 2^142`), while
    small centered `2^-100` under weight `2^100` and small weight `2^-101` over root `2^50` remain exact."""
    x = jnp.asarray([-(2.0 ** 32), 2.0 ** 32], jnp.float32)
    weight = jnp.asarray([2.0, 2.0], jnp.float32)
    bias = jnp.zeros((2,), jnp.float32)
    eps = 2.0 ** 100
    out, pullback = jax.vjp(lambda x_, w_, b_: recurrence_inner.layer_normed(x_, w_, b_, eps),
                            x, weight, bias)
    dx, dw, db = pullback(jnp.asarray([0.0, 2.0 ** 110], jnp.float32))
    assert np.isfinite(np.asarray(out)).all()
    assert float(dw[1]) == 2.0 ** 92, dw
    assert np.isfinite(np.asarray(dx)).all()
    np.testing.assert_array_equal(np.asarray(db), [0.0, 2.0 ** 110])

    def grad_fn(x_, w_):
        return jax.grad(lambda a, b: jnp.sum(
            recurrence_inner.layer_normed(a, b, bias, eps) * jnp.asarray([0.0, 2.0 ** 110], jnp.float32)),
            argnums=(0, 1))(x_, w_)

    _, (ddx, ddw) = jax.jvp(grad_fn, (x, weight),
                            (jnp.asarray([1.0, -1.0], jnp.float32), jnp.asarray([0.5, 0.5], jnp.float32)))
    assert np.isfinite(np.asarray(ddx)).all() and np.isfinite(np.asarray(ddw)).all()

    x_tiny = jnp.asarray([-(2.0 ** -100), 2.0 ** -100], jnp.float32)
    w_huge = jnp.asarray([2.0 ** 100, 2.0 ** 100], jnp.float32)
    out_tiny, pull_tiny = jax.vjp(lambda x_, w_: recurrence_inner.layer_normed(x_, w_, bias, eps),
                                  x_tiny, w_huge)
    np.testing.assert_array_equal(np.asarray(out_tiny), [-(2.0 ** -50), 2.0 ** -50])
    dx_tiny, dw_tiny = pull_tiny(jnp.asarray([0.0, 2.0 ** 50], jnp.float32))
    assert np.isfinite(np.asarray(dx_tiny)).all() and np.isfinite(np.asarray(dw_tiny)).all()


def test_titans_momentum_walk_keeps_cancelling_entering_pair_finite():
    """`recurrence_inner.momentum_walk` and `titans` over four fp32 tokens with `mu = a = 1`, entering
    memory row `[-2^126, -2^126]`, momentum row `[0, 2^126]` and a single write `[2^126, -2^126]` at token
    0 end at `[3 2^126, -2^126]` with finite gradients (row 14200, where summing offsets apart from the
    entering pair overflowed at `4 2^126`)."""
    a = 2.0 ** 126
    mu = jnp.ones((1, 4), jnp.float32)
    kept = jnp.ones((1, 4), jnp.float32)
    real = jnp.ones((1, 4), bool)
    update = jnp.zeros((1, 4, 2), jnp.float32).at[0, 0].set([a, -a])
    momentum = jnp.asarray([[0.0, a]], jnp.float32)
    weights = jnp.asarray([[-a, -a]], jnp.float32)
    (moments, memories), pull = jax.vjp(
        lambda m_, k_, u_, s_, w_: recurrence_inner.momentum_walk(m_, k_, real, u_, s_, w_),
        mu, kept, update, momentum, weights)
    np.testing.assert_array_equal(np.asarray(memories[0, -1]), [3.0 * a, -a])
    np.testing.assert_array_equal(np.asarray(moments[0, -1]), [a, 0.0])
    grads = pull((jnp.zeros_like(moments), jnp.zeros_like(memories).at[0, -1].set([0.25, 0.25])))
    assert all(np.isfinite(np.asarray(g)).all() for g in grads)
    np.testing.assert_array_equal(np.asarray(grads[0][0, 0]), a)
    np.testing.assert_array_equal(np.asarray(grads[2][0, 0]), [1.0, 1.0])
    np.testing.assert_array_equal(np.asarray(grads[3][0]), [1.0, 1.0])
    np.testing.assert_array_equal(np.asarray(grads[4][0]), [0.25, 0.25])
    mem_in = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0].set([-a, -a])
    mom_in = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0].set([0.0, a])
    k = jnp.zeros((1, 4, 1, 2), jnp.float32).at[0, 0, 0, 0].set(1.0)
    v = jnp.zeros((1, 4, 1, 2), jnp.float32).at[0, 0, 0].set([2.0 ** 125, -(2.0 ** 125)])
    theta = jnp.asarray([1.0, 0.0, 0.0, 0.0], jnp.float32).reshape(1, 4, 1)
    alpha = jnp.zeros((1, 4, 1), jnp.float32)
    eta = jnp.ones((1, 4, 1), jnp.float32)
    _, (final_mem, final_mom) = titans(jnp.zeros_like(k), k, v, jnp.ones((1, 2)), jnp.zeros((1, 2)),
                                       theta, alpha, eta, state=(mem_in, mom_in), chunk=4, eps=1.0)
    np.testing.assert_array_equal(np.asarray(final_mem[0, 0, 0]), [3.0 * a, -a])
    np.testing.assert_array_equal(np.asarray(final_mom[0, 0, 0]), [a, 0.0])


def test_ungated_momentum_holds_the_last_real_update_through_padding():
    # Starting gaps retain the entering momentum, internal gaps retain the most recent real update.
    real = jnp.array([[False, True, False, True], [False, False, False, False]])
    update = jnp.arange(8, dtype=jnp.float32).reshape(2, 4, 1)
    m0 = jnp.array([[7.], [9.]])
    w0 = jnp.array([[3.], [-1.]])
    def run(update, m, w):
        return recurrence_inner.momentum_walk(None, None, real, update, m, w)

    (moments, weights), pull = jax.vjp(run, update, m0, w0)
    np.testing.assert_array_equal(moments[..., 0], [[7, 1, 1, 3], [9, 9, 9, 9]])
    np.testing.assert_array_equal(weights[..., 0], [[3, 4, 4, 7], [-1, -1, -1, -1]])
    du, dm, dw = pull((jnp.ones_like(moments), jnp.ones_like(weights)))
    np.testing.assert_array_equal(du[..., 0], [[0, 5, 0, 2], [0, 0, 0, 0]])
    np.testing.assert_array_equal(dm[:, 0], [1, 4])
    np.testing.assert_array_equal(dw[:, 0], [4, 4])


def test_momentum_keeps_both_low_words_while_large_terms_cancel():
    """The small band's residual survives while the large band holds a separate value."""
    large, middle, small = 2.0 ** 126, 2.0 ** 40, 2.0 ** -30
    updates = jnp.array([[large, middle, small, -large, -middle]], jnp.float32)
    gate = jnp.ones_like(updates)
    initial = jnp.zeros((1, 1), jnp.float32)
    _, weights = recurrence_inner.momentum_walk(jnp.zeros_like(gate), gate, gate.astype(bool),
                                                updates[..., None], initial, initial)
    np.testing.assert_array_equal(weights[0, -1, 0], small)


def test_inner_memory_preserves_mixed_binades_cancellations_jvp_and_subnormals():
    """Regression witnesses for `recurrence_inner` (row 14200):
    1. Mixed-binade prefix `[2^126, -2^126, 2^-30]` (and reverse transpose) keeps `2^-30`, and an absent
       momentum token with `S = 2^-30`, `W = 2^126` preserves `S = 2^-30`.
    2. One live token with `mu = a = 1`, `S = 2^25`, `W = -2^25`, `u = 1` (and fp64 `2^54`) returns `W' = 1`.
    3. Single-token JVP with `mu = 1`, `S = 2^127`, `dmu = 1`, `dS = -2^127`, `du = 2^127` stays `2^127`.
    4. `_scaled_ratio` normalizes stored subnormals from bits (`2^-140 / 2^-100 = 2^-40` and derivatives).
    5. Two-token VJP with `mu = [0, 0]`, `a = [0.25, 1]`, `gW = [2^127, 2^127]` keeps `dW_init = 2^126`.
    6. Single-token JVP with `S = 2^-120` and `dmu = 2^13` returns exact `2^-107` without FTZ flush.
    7. Infinite gate `a = +inf` with `W = 1` returns `+inf` (not NaN), while `W = 0` preserves IEEE NaN."""
    # 1a. Mixed-binade forward and reverse-prefix transpose.
    steps = jnp.asarray([2.0 ** 126, -(2.0 ** 126), 2.0 ** -30], jnp.float32)
    zero = jnp.zeros((), jnp.float32)
    out, pull = jax.vjp(lambda e, s: recurrence_inner._prefix_added(0, e, s), zero, steps)
    assert float(out[-1]) == np.float32(2.0 ** -30), out
    de, ds = pull(steps)
    assert float(de) == np.float32(2.0 ** -30), de
    assert float(ds[0]) == np.float32(2.0 ** -30), ds

    # 1b. Absent momentum token identity with mixed binades across S and W.
    mu0, a0 = jnp.zeros((1, 1), jnp.float32), jnp.zeros((1, 1), jnp.float32)
    absent = jnp.zeros((1, 1), bool)
    s_small = jnp.asarray([[2.0 ** -30]], jnp.float32)
    w_large = jnp.asarray([[2.0 ** 126]], jnp.float32)
    m_abs, w_abs = recurrence_inner.momentum_walk(mu0, a0, absent, jnp.zeros((1, 1, 1), jnp.float32),
                                                  s_small, w_large)
    assert float(m_abs[0, 0, 0]) == np.float32(2.0 ** -30), m_abs
    assert float(w_abs[0, 0, 0]) == np.float32(2.0 ** 126), w_abs

    # 2. Entering-state cancellation in momentum_walk (fp32 and fp64).
    one_g = jnp.ones((1, 1), jnp.float32)
    live1 = jnp.ones((1, 1), bool)
    _, w_f32 = recurrence_inner.momentum_walk(
        one_g, one_g, live1, jnp.ones((1, 1, 1), jnp.float32),
        jnp.asarray([[2.0 ** 25]], jnp.float32), jnp.asarray([[-(2.0 ** 25)]], jnp.float32))
    assert float(w_f32[0, 0, 0]) == 1.0, w_f32
    with jax.enable_x64(new_val=True):
        one_64 = jnp.ones((1, 1), jnp.float64)
        _, w_f64 = recurrence_inner.momentum_walk(
            one_64, one_64, live1, jnp.ones((1, 1, 1), jnp.float64),
            jnp.asarray([[2.0 ** 54]], jnp.float64), jnp.asarray([[-(2.0 ** 54)]], jnp.float64))
        assert float(w_f64[0, 0, 0]) == 1.0, w_f64

    # 3. Single-token JVP with cancelling tangent terms near FLT_MAX.
    big = np.float32(2.0 ** 127)
    primals = (one_g, one_g, jnp.zeros((1, 1, 1), jnp.float32),
               jnp.asarray([[big]], jnp.float32), jnp.zeros((1, 1), jnp.float32))
    tangents = (one_g, jnp.zeros_like(one_g), jnp.full((1, 1, 1), big, jnp.float32),
                jnp.asarray([[-big]], jnp.float32), jnp.zeros((1, 1), jnp.float32))
    _, (ds_t, dw_t) = jax.jvp(
        lambda m_, a_, u_, s_, w_: recurrence_inner.momentum_walk(m_, a_, live1, u_, s_, w_),
        primals, tangents)
    assert float(ds_t[0, 0, 0]) == big, ds_t
    assert float(dw_t[0, 0, 0]) == big, dw_t

    # 4. Stored subnormal inputs in _scaled_ratio whose quotient and derivatives are normal.
    sub = jax.lax.bitcast_convert_type(jnp.uint32(1 << 9), jnp.float32)  # 2^-140
    norm_root = jnp.asarray(np.float32(2.0 ** -100))
    ratio, pull_r = jax.vjp(lambda r, f: recurrence_inner._scaled_ratio(1, r, f), norm_root, sub)
    assert float(ratio) == np.float32(2.0 ** -40), ratio
    dr, df = pull_r(jnp.asarray(np.float32(2.0 ** -40)))
    assert float(dr) == np.float32(-(2.0 ** 20)), dr
    assert float(df) == np.float32(2.0 ** 60), df
    with jax.enable_x64(new_val=True):
        sub64 = jax.lax.bitcast_convert_type(jnp.uint64(1 << 24), jnp.float64)  # 2^-1050
        r64 = recurrence_inner._scaled_ratio(1, jnp.asarray(2.0 ** -1010, jnp.float64), sub64)
        assert float(r64) == 2.0 ** -40, r64
    # 5. Two-token reverse walk keeps wide banded adjoint through first-token retained-weight gate.
    live2 = jnp.ones((1, 2), bool)
    z_u2 = jnp.zeros((1, 2, 1), jnp.float32)
    z_s = jnp.zeros((1, 1), jnp.float32)
    _, pull_vjp = jax.vjp(
        lambda m_, a_, u_, s_, w_: recurrence_inner.momentum_walk(m_, a_, live2, u_, s_, w_),
        jnp.zeros((1, 2), jnp.float32), jnp.asarray([[0.25, 1.0]], jnp.float32), z_u2, z_s, z_s)
    _, _, _, _, dw_init = pull_vjp((jnp.zeros((1, 2, 1), jnp.float32),
                                    jnp.full((1, 2, 1), big, jnp.float32)))
    assert float(dw_init[0, 0]) == np.float32(2.0 ** 126), dw_init

    # 6. Small operand times large tangent gate stays in normal small band without FTZ flush.
    s_tiny = jnp.asarray([[2.0 ** -120]], jnp.float32)
    z_g1 = jnp.zeros((1, 1), jnp.float32)
    z_u1 = jnp.zeros((1, 1, 1), jnp.float32)
    _, (ds_small, dw_small) = jax.jvp(
        lambda m_, a_, u_, s_, w_: recurrence_inner.momentum_walk(m_, a_, live1, u_, s_, w_),
        (z_g1, z_g1, z_u1, s_tiny, z_s),
        (jnp.asarray([[2.0 ** 13]], jnp.float32), z_g1, z_u1, z_s, z_s))
    assert float(ds_small[0, 0, 0]) == np.float32(2.0 ** -107), ds_small
    assert float(dw_small[0, 0, 0]) == np.float32(2.0 ** -107), dw_small

    # 7. Infinite gate applies IEEE arithmetic once to the represented state (no inf * 0 from empty band).
    _, w_inf = recurrence_inner.momentum_walk(
        z_g1, jnp.asarray([[jnp.inf]], jnp.float32), live1, z_u1, z_s, jnp.ones((1, 1), jnp.float32))
    assert np.isposinf(np.asarray(w_inf[0, 0, 0])), w_inf
    _, w_nan = recurrence_inner.momentum_walk(
        z_g1, jnp.asarray([[jnp.inf]], jnp.float32), live1, z_u1, z_s, z_s)
    assert np.isnan(np.asarray(w_nan[0, 0, 0])), w_nan
    # Large gate + high-band scaling back to normal range avoids overflow in reverse walk.
    _, pull_vjp2 = jax.vjp(
        lambda m_, a_, u_, s_, w_: recurrence_inner.momentum_walk(m_, a_, live2, u_, s_, w_),
        jnp.zeros((1, 2), jnp.float32), jnp.asarray([[2.0 ** -30, 2.0 ** 30]], jnp.float32), z_u2, z_s, z_s)
    _, _, _, _, dw_init2 = pull_vjp2((z_u2, jnp.full((1, 2, 1), 2.0 ** 100, jnp.float32)))
    assert float(dw_init2[0, 0]) == np.float32(2.0 ** 100), dw_init2


@pytest.mark.mesh(devices=2)
def test_a_width_sharded_momentum_walk_accepts_replicated_entering_states():
    mesh = Mesh(np.array(jax.devices()[:2]), ('width',), axis_types=(jax.sharding.AxisType.Explicit,))
    u = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    m = np.ones(u.shape[:2], np.float32)
    s = np.zeros((2, 4), np.float32)

    def loss(s, u):
        x, y = recurrence_inner.momentum_walk(m, m, m.astype(bool), u, s, s)
        return x.sum() + y.sum()

    fn = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
    expected = fn(s, u)
    with jax.set_mesh(mesh):
        actual = fn(jax.device_put(s, jax.sharding.NamedSharding(mesh, P())),
                    jax.device_put(u, jax.sharding.NamedSharding(mesh, P(None, None, 'width'))))
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.mesh(devices=2)
def test_inner_memory_pullbacks_under_shadowed_vmap_in_checked_shard_map():
    """Differentiating `layer_normed`, `_prefix_added`, and `momentum_walk` under a local
    `vmap(axis_name='data')` inside a checked `shard_map` over `'data'` leaves manual-axis sums to
    `linear_map`'s transpose instead of running an internal `psum` (row 14200, `lanes.batched_pullback`)."""
    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))
    x = jnp.arange(1, 25, dtype=jnp.float32).reshape(2, 3, 4)
    w = jnp.ones((4,), jnp.float32)
    b = jnp.zeros((4,), jnp.float32)
    mu = jnp.full((2, 3, 2), 0.5, jnp.float32)
    a_g = jnp.full((2, 3, 2), 0.75, jnp.float32)
    real = jnp.ones((2, 3, 2), bool)
    upd = jnp.arange(1, 49, dtype=jnp.float32).reshape(2, 3, 2, 4)
    init_s = jnp.ones((4,), jnp.float32)
    init_w = jnp.full((4,), 2.0, jnp.float32)

    def body(weight, s0, w0, xl, mul, al, reall, updl):
        ln = recurrence_inner.layer_normed(xl, weight, b, 1e-5)
        pref = recurrence_inner._prefix_added(0, s0, updl)
        ms, ws = recurrence_inner.momentum_walk(mul, al, reall, updl, s0, w0)
        return jnp.sum(ln) + jnp.sum(pref) + jnp.sum(ms) + jnp.sum(ws)

    def sharded_loss(weight, s0, w0):
        def per_device(x_d, mu_d, a_d, real_d, upd_d):
            lanes = jax.vmap(functools.partial(body, weight, s0, w0), axis_name='data')(
                x_d[0], mu_d[0], a_d[0], real_d[0], upd_d[0])
            return jax.lax.psum(jnp.sum(lanes), 'data')

        return jax.shard_map(per_device, mesh=mesh, in_specs=(P('data'),) * 5, out_specs=P(),
                             check_vma=True)(x, mu, a_g, real, upd)

    def plain_loss(weight, s0, w0):
        lanes = jax.vmap(functools.partial(body, weight, s0, w0))(
            x.reshape(6, 4), mu.reshape(6, 2), a_g.reshape(6, 2), real.reshape(6, 2), upd.reshape(6, 2, 4))
        return jnp.sum(lanes)

    got = jax.jit(jax.grad(sharded_loss, argnums=(0, 1, 2)))(w, init_s, init_w)
    want = jax.jit(jax.grad(plain_loss, argnums=(0, 1, 2)))(w, init_s, init_w)
    for g, ref in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(ref))
