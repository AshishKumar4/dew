"""Rime's diagonal and normalized channel walks held to their portable math (check 1).

Its cells run generation.CHOICES' `diagonal_scan` and `wkv4`, each op's kernel named (`generation.chosen`):
HGRN's diagonal scan (`kernels.diagonal.diagonal_scan`) and RWKV4's WKV (`kernels.rwkv4.wkv4`), over 16-bit or
fp32 operands from an entering state, whole rows or packed ones. Each output and final state and every
operand's gradient is held to the same call on the portable math ('xla', check 1), the op's recurrence a token
at a time in float64 the truth. What each serves is its selector's (`diagonal.DIAGONAL_SCAN`, `rwkv4.WKV4`).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell, ran_alone
from reference_error import assert_as_exact

from dew._rime.composites import walks as rime_walks
from dew.nn.kernels import diagonal, generation, rwkv4
from dew.nn.kernels.selection import KernelRefused

OPS = {"diagonal_scan": diagonal.DIAGONAL_SCAN, "wkv4": rwkv4.WKV4}
"""Each op the walks serve, by its choice: its selector."""

CHOICES = frozenset(OPS)
"""The generation.CHOICES entries the family's cells run (row 184): the walks' selectors'."""

KERNELS = {choice: frozenset(kernel.name for kernel in op.kernels if not kernel.generic)
           for choice, op in OPS.items()}
"""The kernels each choice's cells run under test (row 4513), its selector's every kernel but the generic
one each is held to."""

KERNEL = {choice: kernel for choice, (kernel,) in KERNELS.items()}
"""The kernel each op's cells hold to the portable math, its selector's one walk."""

LENGTH = 300
"""A cell's tokens: several spans a row at every generation's facts."""

SEEDS = 8
"""A cell's declared draws against the portable math (check 1)."""


ROWS = 2
"""A draw's rows."""

WIDE = 128
"""An RWKV4 draw's channels: a warpgroup's, a channel a thread."""

CHANNELS = 256
"""An HGRN draw's channels."""


def differentiated(fn):
    """`fn(*operands, starts)` as `run(*operands, starts, cotangents)`, which returns its output and final
    state and the gradients of every operand under the cotangents (`starts` is no input of a gradient)."""
    def run(*given):
        *operands, starts, cotangents = given
        out, pull = jax.vjp(lambda *operands: fn(*operands, starts), *operands)
        return out, *pull(cotangents)

    return run


def token_by_token(x, g, state, starts):
    """HGRN's diagonal recurrence a token at a time, as fla's naive HGRN writes it (fla/ops/hgrn/naive.py):
    each token's state `exp(g_t) h_{t-1} + x_t` its output, the last the final state; a document's first
    token (`starts`) its own write alone; a log decay a group of adjacent channels where `g` is narrower."""
    g = jnp.repeat(g, x.shape[-1] // g.shape[-1], axis=-1)

    def step(h, token):
        x_t, g_t, first = token
        h = jnp.where(first[:, None], x_t, jnp.exp(g_t) * h + x_t)
        return h, h

    if starts is None:
        starts = jnp.zeros(x.shape[:2], bool)
    final, out = jax.lax.scan(step, state, (jnp.moveaxis(x, 1, 0), jnp.moveaxis(g, 1, 0), starts.T))
    return jnp.moveaxis(out, 0, 1), final


@functools.cache
def as_fla(fn):
    """An RWKV4 walk `fn`, its final carry read as fla's three parts: its frame's key and age as the maximum
    they stand for (`eps = fma(age, w, key)`), so arms of different widths compare by value: a near tie in one
    width can give the frame to another key than in the other, its eps apart by that rounding alone."""
    def run(time_decay, *operands):
        out, final = fn(time_decay, *operands)
        decay = jnp.broadcast_to(-jnp.exp(jnp.asarray(time_decay, final.dtype)), final[:, 2].shape)
        eps = jax.lax.fma(rime_walks.wkv4_ages(final).astype(final.dtype), decay, final[:, 2])
        return out, jnp.stack([final[:, 0], final[:, 1], eps], axis=1)

    return run


def fla_rwkv4(time_decay, time_first, key, value, state, starts):
    """RWKV4's WKV a token at a time as fla's kernel steps it (fla/ops/rwkv4/fused_recurrent.py:94-114), its
    own and not Dew's walk: the running maximum `eps` decayed by adding `w` each token, not aged from the key
    that set it, in the inputs' precision and at least fp32. `state` is fla's carry `[B, 3, C]` (alpha, beta,
    eps), a document's first token (`starts`) entering an empty past; returns the outputs in the inputs'
    dtype and fla's final carry."""
    work = jnp.promote_types(jnp.result_type(key, value), jnp.float32)
    w, u = -jnp.exp(jnp.asarray(time_decay, work)), jnp.asarray(time_first, work)
    first = jnp.zeros(key.shape[:2], bool) if starts is None else jnp.asarray(starts, bool)

    def step(carry, token):
        k, v, fresh = token
        k, v = k.astype(work), v.astype(work)
        alpha, beta = (jnp.where(fresh[:, None], 0.0, part) for part in carry[:2])
        eps = jnp.where(fresh[:, None], -jnp.inf, carry[2])
        tau = jnp.maximum(u + k, eps)
        past, present = jnp.exp(eps - tau), jnp.exp(u + k - tau)
        out = (past * alpha + present * v) / (past * beta + present)
        decayed = w + eps
        eps = jnp.maximum(decayed, k)
        kept, added = jnp.exp(decayed - eps), jnp.exp(k - eps)
        return (kept * alpha + added * v, kept * beta + added, eps), out

    entering = tuple(jnp.asarray(state)[:, part].astype(work) for part in range(3))
    final, out = jax.lax.scan(step, entering, (jnp.moveaxis(key, 1, 0), jnp.moveaxis(value, 1, 0), first.T))
    return jnp.moveaxis(out, 0, 1).astype(jnp.result_type(key, value)), jnp.stack(final, axis=1)


TRUTHS = {"diagonal_scan": token_by_token, "wkv4": fla_rwkv4}
"""Each op's recurrence a token at a time, its cells' truth in float64: fla's naive HGRN and its RWKV4, each
fla's own (`as_fla` reads a walk's final carry as fla's)."""


def _starts(rng: np.random.Generator, length: int, packed: bool) -> np.ndarray:
    """Each row's documents' first tokens where `packed` (a row's first among them, three more at random),
    else none."""
    starts = np.zeros((ROWS, length), bool)
    if packed:
        starts[:, 0] = [True, False]
        starts[:, rng.integers(1, length, size=3)] = True
    return starts


def _diagonal_draw(seed: int, length: int, dtype, packed: bool):
    """HGRN's operands: writes normal in `dtype`, log forget gates `log sigmoid(n + 2)` (HGRN's forget gate a
    sigmoid, most near one), a state entering, fp32, the documents (`_starts`) and the cotangents last."""
    rng = np.random.default_rng([1453, seed, length])
    x = rng.standard_normal((ROWS, length, CHANNELS))
    g = -np.logaddexp(0.0, -(rng.standard_normal((ROWS, length, CHANNELS)) + 2.0))
    state = rng.standard_normal((ROWS, CHANNELS))
    starts = _starts(rng, length, packed)
    cotangents = (rng.standard_normal(x.shape).astype(dtype),
                  rng.standard_normal(state.shape).astype(np.float32))
    return x.astype(dtype), g.astype(np.float32), state.astype(np.float32), starts, cotangents


def wkv4_draw(seed: int, length: int, dtype, packed: bool):
    """RWKV4's operands: a channel's decay and bonus, keys spread over a few units (the running maximum's
    range) and values in `dtype`, fla's carry entering (`rwkv4.wkv4` reads its eps as a key of no age) whose
    denominator is positive and numerator its values' mean's scale, fp32, the documents (`_starts`) and the
    cotangents last, the final carry's read as fla's (`as_fla`)."""
    normal = np.random.default_rng([1455, seed, length]).standard_normal
    time_decay, time_first = normal((WIDE,)), normal((WIDE,))
    key, value = 2.0 * normal((ROWS, length, WIDE)), normal((ROWS, length, WIDE))
    beta = np.exp(normal((ROWS, WIDE)))
    state = np.stack([beta * normal((ROWS, WIDE)), beta, normal((ROWS, WIDE))], axis=1)
    starts = _starts(np.random.default_rng([1455, seed]), length, packed)
    cotangents = (normal(key.shape).astype(dtype), normal(state.shape).astype(np.float32))
    return (time_decay.astype(np.float32), time_first.astype(np.float32), key.astype(dtype),
            value.astype(dtype), state.astype(np.float32), starts, cotangents)


def _step(choice: str, kernel: str):
    """`choice`'s op on `kernel` (`generation.chosen`): its outputs and gradients."""
    def run(*operands):
        with generation.chosen(**{choice: kernel}):
            if choice == "diagonal_scan":
                return diagonal.diagonal_scan(*operands[:3], starts=operands[3])
            return as_fla(rwkv4.wkv4)(*operands)

    return differentiated(run)


def _drawn(case: dict[str, str]):
    """A draw of `case`'s rows by seed (`_diagonal_draw`, `wkv4_draw`)."""
    dtype, packed = jnp.dtype(case["dtype"]), case["documents"] == "packed"
    draw = _diagonal_draw if case["op"] == "diagonal_scan" else wkv4_draw
    return lambda seed: draw(seed, LENGTH, dtype, packed)


@functools.cache
def _taken(case: tuple[tuple[str, str], ...]) -> bool:
    """Whether the op's selector gives `case` the kernel under its generation, traced (`jax.eval_shape`)."""
    named = dict(case)
    with generation.assumed(named["generation"]), generation.routes() as found:
        try:
            jax.eval_shape(_step(named["op"], KERNEL[named["op"]]), *_drawn(named)(0))
        except KernelRefused:
            return False
    return any(route.choice == named["op"] and route.kernel == KERNEL[named["op"]] for route in found)


def supported(case: dict[str, str]) -> bool:
    """Whether the op's selector serves `case` on its GPU (tests/kernel_matrix.py, `_taken`)."""
    return _taken(tuple(case.items()))


CASES = (
    ('sm90', 'diagonal_scan', 'bfloat16', 'one'),
    ('sm90', 'wkv4', 'float32', 'packed'),
    ('sm80', 'diagonal_scan', 'bfloat16', 'packed'),
    ('sm80', 'wkv4', 'float32', 'one'),
    ('sm90', 'diagonal_scan', 'float32', 'one'),
    ('sm90', 'wkv4', 'bfloat16', 'one'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the selectors serve
(`kernel_matrix.covering("channel_walk")`, regenerated where the axes or the selectors' support change)."""


@matrix_cell("channel_walk", CASES)
def a_channel_walks_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """`case`'s op on its GPU on the walk, on par with its portable math (check 1, its recurrence a token at a
    time in float64 the truth): its outputs and final state and every operand's gradient. Its routes are its
    family's (`CHOICES`)."""
    named = dict(zip(AXES["channel_walk"], case, strict=True))
    op = named["op"]
    with generation.routes() as found:
        assert_as_exact(_step(op, KERNEL[op]), _step(op, "xla"), _drawn(named), "-".join(case),
                        seeds=SEEDS, truth_fn=jax.jit(differentiated(TRUTHS[op])))
    # The portable diagonal scan uses a width-one gated delta rule on XLA.
    ran_alone(found, (op, KERNEL[op]), {op})
