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
from test_recurrence_chunk import hosted, sigmoid, unit

from dew.nn.kernels import recurrence_inner

ROWS, LENGTH, HEADS, WIDTH, CHUNK = 2, 40, 2, 16, 16
"""Two whole mini-batches of 16 tokens and a part one."""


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


def _pair(*rows):
    """`[1, len(rows), 1, len(rows[0])]` fp32 from `rows`."""
    return jnp.asarray(rows, jnp.float32).reshape(1, len(rows), 1, len(rows[0]))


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


@pytest.mark.usefixtures("accurate_forms")
def test_ttts_prefix_keeps_cancelling_large_and_small_steps_finite():
    """TTT-Linear over four fp32 tokens in one mini-batch under the accurate forms (its prefix double-float's,
    `recurrence_inner._prefix_added`): (1) cancelling steps `(2^24, 0, 1, -2^24)` and `(2^24, 1, 0, -2^24)`
    keep `1`, and (2) four steps of `-0.98` into an entering bias of `2^25` leave `2^25 - 4`."""
    q = jnp.zeros((1, 4, 1, 2), jnp.float32)
    k = jnp.zeros_like(q)
    affine = (jnp.ones((1, 2), jnp.float32), jnp.zeros((1, 2), jnp.float32))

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


@pytest.mark.usefixtures("accurate_forms")
def test_momentum_keeps_both_low_words_while_large_terms_cancel():
    """Under the run's accurate forms, the momentum walk's two bands (`recurrence_inner.BANDED`): the small
    band's residual survives while the large band holds a separate value."""
    large, middle, small = 2.0 ** 126, 2.0 ** 40, 2.0 ** -30
    updates = jnp.array([[large, middle, small, -large, -middle]], jnp.float32)
    gate = jnp.ones_like(updates)
    initial = jnp.zeros((1, 1), jnp.float32)
    _, weights = recurrence_inner.momentum_walk(jnp.zeros_like(gate), gate, gate.astype(bool),
                                                updates[..., None], initial, initial)
    np.testing.assert_array_equal(weights[0, -1, 0], small)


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
    `linear_map`'s transpose instead of running an internal `psum` (row 14200, `lanes.batched_pullback`):
    rows normalized to `±1` exactly (no epsilon), so the weight's sum over the lanes is exact in either
    order, and an internal `psum` counting it twice is what the bitwise comparison finds."""
    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))
    x = (4 * jnp.arange(6, dtype=jnp.float32)[:, None] + jnp.asarray([0.0, 0.0, 2.0, 2.0])).reshape(2, 3, 4)
    w = jnp.ones((4,), jnp.float32)
    b = jnp.zeros((4,), jnp.float32)
    mu = jnp.full((2, 3, 2), 0.5, jnp.float32)
    a_g = jnp.full((2, 3, 2), 0.75, jnp.float32)
    real = jnp.ones((2, 3, 2), bool)
    upd = jnp.arange(1, 49, dtype=jnp.float32).reshape(2, 3, 2, 4)
    init_s = jnp.ones((4,), jnp.float32)
    init_w = jnp.full((4,), 2.0, jnp.float32)

    def body(weight, s0, w0, xl, mul, al, reall, updl):
        ln = recurrence_inner.layer_normed(xl, weight, b, 0.0)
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


@pytest.mark.parametrize(('absent', 'eps'), [('tail', None), ('all', 0.0), ('all', -0.75)],
                         ids=['last two absent', 'all absent, no epsilon', 'all absent, a negative epsilon'])
@pytest.mark.parametrize('memory', ['titans', 'ttt'])
def test_an_absent_tokens_output_is_zero_and_pulls_back_nothing(memory, absent, eps):
    """A call over five tokens, its last two absent (`absent_tail`) or every one absent at a LayerNorm epsilon
    of zero or below (a layer's own, taken as given), the inner loss's affine bias nonzero: its outputs there
    zero, and a cotangent on them alone pulls nothing back to any operand, its absent rows' roots one
    (`recurrence_inner.layer_normed`'s `live`), where each output the affine's bias (its zero readout's
    LayerNorm) and pulled its cotangent back to the bias (the 2026-11-28 audit's C5, row 14239), and a zero
    row's `0 / 0` or a negative epsilon's root met its zero cotangent as NaN (that fix's head review)."""
    if absent == 'tail':
        absent_outputs_pull_back_nothing(memory, absent_tail(memory)[3])
    else:
        absent_outputs_pull_back_nothing(memory, jnp.zeros((1, 5), bool), eps=eps)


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


@pytest.mark.usefixtures("accurate_forms")
def test_titans_steps_below_its_memorys_last_place_are_kept_as_its_general_path_keeps_them():
    """Under the run's accurate forms (`recurrence_inner.BANDED`; the fast forms step it in fp32 as the
    references do, a step a token into the memory), Titans' form over four tokens of one mini-batch that
    write nothing (a rate of zero), under a momentum of one and nothing forgotten, its entering memory
    `2^25` at an entry and its momentum `-0.98` there: each token steps the memory by the momentum, and the
    four steps walked apart from the entering memory (`recurrence_inner.momentum_walk`, the in-context
    memory's general path's walk) leave `2^25 - 4`, the recurrence's `2^25 - 3.92` rounded once, where a step
    a token rounded each into the memory and left it `2^25` (row 14199, 79g's review)."""
    memory = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0, 0].set(2.0 ** 25)
    momentum = jnp.zeros((1, 1, 2, 2), jnp.float32).at[0, 0, 0, 0].set(-0.98)
    zero, gate = jnp.zeros((1, 4, 1, 2), jnp.float32), jnp.zeros((1, 4, 1), jnp.float32)
    _, (final, moved) = titans(zero, zero, zero, jnp.ones((1, 2)), jnp.zeros((1, 2)), gate, gate, gate + 1.0,
                               state=(memory, momentum), chunk=4)
    assert float(final[0, 0, 0, 0]) == 2.0 ** 25 - 4, final[0, 0]
    assert float(moved[0, 0, 0, 0]) == float(np.float32(-0.98)), moved[0, 0]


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
