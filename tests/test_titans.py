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
