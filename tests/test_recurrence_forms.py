"""The portable route's chunk forms (`recurrence_forms`) under a strided readout: one row emitted per group of
updates while a document's window and a walk's hooks use update indices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.nn.kernels.recurrence_forms import RESET, Transition, forms

TOKENS, KEY, VALUE = 128, 16, 32
GATED = ("q", "k", "v", "g", "beta")


def gated_delta(h, q, k, v, g, beta):
    """The gated delta rule `h = exp(g) (h - beta k (k^T h)) + beta k v^T`."""
    del q
    return jnp.exp(g) * (h - beta * k[:, None] * (k @ h)[None, :]) + beta * k[:, None] * v[None, :]


def gated_readout(h, q, k, v, g, beta):
    del k, v, g, beta
    return (q @ h) * q.shape[-1] ** -0.5


def gated_draw(seed):
    """Unit keys (a correction of strength beta < 1 stays a contraction), decays to 1e-3 a token."""
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((TOKENS, KEY))
    return (jnp.asarray(rng.standard_normal((TOKENS, KEY)), jnp.float32),
            jnp.asarray(k / np.linalg.norm(k, axis=-1, keepdims=True), jnp.float32),
            jnp.asarray(rng.standard_normal((TOKENS, VALUE)), jnp.float32),
            jnp.asarray(-(10.0 ** rng.uniform(-3, 0, TOKENS)), jnp.float32),
            jnp.asarray(rng.uniform(0.05, 0.95, TOKENS), jnp.float32))


def _forms(stride):
    """The gated delta rule's forms read every update and every `stride`-th, its resets marked."""
    def at(interval):
        shapes = {"q": (KEY,), "k": (KEY,), "v": (VALUE,), "g": (), "beta": (), RESET: ()}
        operands = {name: jax.ShapeDtypeStruct((interval, *shape), bool if name == RESET else jnp.float32)
                    for name, shape in shapes.items()}
        return forms(Transition.of(operands, delta=True, scale=KEY ** -0.5, readout_stride=interval))

    return at(1), at(stride)


def _operands(parts, first, direction, stride, *, strided):
    chunk = dict(zip(GATED, parts, strict=True), first=first)
    emits = slice(stride - 1, None, stride)
    if strided:
        return {**chunk, "q": chunk["q"][emits]}, direction
    return chunk, jnp.zeros((len(first), VALUE), direction.dtype).at[emits].set(direction)


@pytest.mark.parametrize(("stride", "origin", "through"), [
    (2, 2, 21), (3, 3, 20), (3, 2, 21),
], ids=["s2-aligned", "s3-aligned", "s3-offstride"])
def test_strided_readout_window_and_forked_hooks_match_unstrided(stride, origin, through):
    """Walked hooks for strided readouts over forked documents with a reset keep
    update-space indices while emitting and differentiating `T // stride` rows."""
    chunk = 24
    readouts = chunk // stride
    forms_full, forms_strided = _forms(stride)
    first_mask = jnp.zeros((chunk,), bool).at[origin].set(True)

    def window_draw(seed):
        rng = np.random.default_rng([97151, stride, origin, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (*parts, jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32))

    def strided_window(*xs):
        *parts, h0 = xs
        chunk_map = dict(zip(GATED, parts, strict=True), first=first_mask)
        strided_map = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
        prep = forms_strided.prepare(strided_map, window=(origin, through))
        final, kept = forms_strided.step(h0, prep)
        out = forms_strided.mapped(prep, h0, kept)
        assert out.shape == (readouts, VALUE)
        return out, final

    def window_ref(*xs):
        q, k, v, g, beta, h0 = xs

        def step(h, token):
            t, qt, kt, vt, gt, bt = token
            inside = (t >= origin) & (t <= through)
            h_next = jnp.where(inside, gated_delta(h, qt, kt, vt, gt, bt), h)
            y = jnp.where(inside, gated_readout(h_next, qt, kt, vt, gt, bt), jnp.zeros((VALUE,), h.dtype))
            return h_next, y

        final, outs = jax.lax.scan(step, h0, (jnp.arange(chunk), q, k, v, g, beta))
        return outs[stride - 1::stride], final

    assert_as_exact(jax.jit(strided_window), jax.jit(window_ref), window_draw,
                    f"strided window stride={stride} origin={origin}", seeds=8)

    def before(t, h, step, carried):
        return jnp.where(t == origin, carried[0], h), step, carried

    def after(t, h, out, carried):
        return out, (carried[0], jnp.where(t == through, h, carried[1]))

    def forked_draw(seed):
        rng = np.random.default_rng([97152, stride, origin, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (
            *parts,
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((readouts, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
        )

    def run_forked(forms, xs, *, strided: bool):
        *parts, h0, slot, d_out_s, d_h, d_slot = xs
        carried0 = (slot, jnp.zeros_like(slot))
        fed, d_out = _operands(parts, first_mask, d_out_s, stride, strided=strided)
        out, h, own = forms.replay(fed, h0, (before, after, carried0))
        dh, dops, down = forms.backward(
            fed, h0, d_h, d_out, (before, after, carried0, (jnp.zeros_like(slot), d_slot)))
        if strided:
            assert out.shape == (readouts, VALUE) and dops["q"].shape == (readouts, KEY)
            return (out, h, own[1], dh, dops["q"], *(dops[n] for n in ("k", "v", "g", "beta")), down[0])
        return (out[stride - 1::stride], h, own[1], dh, dops["q"][stride - 1::stride],
                *(dops[n] for n in ("k", "v", "g", "beta")), down[0])

    def forked_ref(*xs):
        q, k, v, g, beta, h0, slot, d_out_s, d_h, d_slot = xs
        carried0 = (slot, jnp.zeros_like(slot))

        def fwd(q_in, k_in, v_in, g_in, beta_in, h_in, carried_in):
            def step(state, token):
                h, own = state
                t, qt, kt, vt, gt, bt = token
                # The replay's hooks (`before(t, h, step, carried)`, `after(t, h, out, carried)`), the step
                # unread here.
                h, _, own = before(t, h, None, own)
                h = gated_delta(h, qt, kt, vt, gt, bt)
                out, own = after(t, h, gated_readout(h, qt, kt, vt, gt, bt), own)
                return (h, own), out

            (h_end, own_end), outs = jax.lax.scan(
                step, (h_in, carried_in), (jnp.arange(chunk), q_in, k_in, v_in, g_in, beta_in))
            return outs[stride - 1::stride], h_end, own_end[1]

        (out_f, h_f, own_f), pull = jax.vjp(fwd, q, k, v, g, beta, h0, carried0)
        dq_f, dk_f, dv_f, dg_f, dbeta_f, dh_f, down_f = pull((d_out_s, d_h, d_slot))
        return out_f, h_f, own_f, dh_f, dq_f[stride - 1::stride], dk_f, dv_f, dg_f, dbeta_f, down_f[0]

    assert_as_exact(jax.jit(lambda *xs: run_forked(forms_strided, xs, strided=True)),
                    jax.jit(lambda *xs: run_forked(forms_full, xs, strided=False)), forked_draw,
                    f"strided forked hooks stride={stride} origin={origin}", seeds=8,
                    truth_fn=jax.jit(forked_ref))


@pytest.mark.parametrize("stride", [2, 3], ids=["s2", "s3"])
def test_a_strided_replays_hook_rescales_the_query_its_emitting_row_reads(stride):
    """Under `readout_stride > 1` a `before` hook rescales an emitting row's readout-only query and its
    cotangent as the unstrided replay does, and a hook taking a reset's flag returns the row's operands
    without it."""
    chunk = 12
    readouts = chunk // stride
    forms_full, forms_strided = _forms(stride)
    # Documents starting at a substep and at an emitting row of either stride.
    first = jnp.zeros((chunk,), bool).at[jnp.asarray([4, 7, 8])].set(True)

    def scaled(t, q):
        return q * (1.0 + 0.25 * t).astype(q.dtype)

    def before(t, h, step, memory):
        h = jnp.where(step["first"], memory, h)
        kept = {name: value for name, value in step.items() if name != "first"}
        # A substep that emits nothing takes no query.
        return h, ({**kept, "q": scaled(t, kept["q"])} if "q" in kept else kept), memory

    def after(t, h, out, memory):
        return out, memory

    def draw(seed):
        rng = np.random.default_rng([97153, stride, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (*parts, *(jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32) for _ in range(2)),
                jnp.asarray(rng.standard_normal((readouts, VALUE)), jnp.float32))

    def run(forms, xs, *, strided: bool):
        *parts, h0, memory, d_out_s = xs
        fed, d_out = _operands(parts, first, d_out_s, stride, strided=strided)
        out, _, _ = forms.replay(fed, h0, (before, after, memory))
        _, dops, _ = forms.backward(fed, h0, jnp.zeros_like(h0), d_out,
                                    (before, after, memory, jnp.zeros_like(memory)))
        return (out, dops["q"]) if strided else (out[stride - 1::stride], dops["q"][stride - 1::stride])

    def truth(*xs):
        *parts, h0, memory, d_out_s = xs

        def forward(q, k, v, g, beta, h_in):
            def step(h, token):
                t, starts, qt, kt, vt, gt, bt = token
                h = gated_delta(jnp.where(starts, memory, h), qt, kt, vt, gt, bt)
                return h, gated_readout(h, scaled(t, qt), kt, vt, gt, bt)

            tokens = (jnp.arange(chunk), first, q, k, v, g, beta)
            return jax.lax.scan(step, h_in, tokens)[1][stride - 1::stride]

        out, pull = jax.vjp(forward, *parts, h0)
        return out, pull(d_out_s)[0][stride - 1::stride]

    assert_as_exact(jax.jit(lambda *xs: run(forms_strided, xs, strided=True)),
                    jax.jit(lambda *xs: run(forms_full, xs, strided=False)), draw,
                    f"strided hook's query stride={stride}", seeds=8, truth_fn=jax.jit(truth))


@pytest.mark.parametrize("size", [2, 4, 8])
def test_the_doubling_is_the_systems_inverse(size):
    """The solve's inverse by doubling (`recurrence_algebra.doubled`), evaluated over the reals, is exactly
    `(I - a)^-1` of a symbolic strictly lower `a` at sizes 2, 4 and 8, every level's join among them, and the
    forms' inverse (`recurrence_forms._lowered`) pulls back through its law's transpose as the doubling's
    own derivative does, its strict lower triangle alone taking part."""
    import algebra_laws as laws
    from sympy.core.symbol import Symbol

    from dew.nn.kernels import recurrence_algebra, recurrence_forms

    def doubled(a):
        return recurrence_algebra.doubled(a, lambda name, left, right: left @ right)

    closed = jax.make_jaxpr(doubled)(jax.ShapeDtypeStruct((size, size), jnp.float32))
    symbols = [[Symbol(f"a_{i}_{j}", real=True) for j in range(size)] for i in range(size)]
    a = np.tril(np.asarray(symbols, dtype=object), -1)
    inverse, = laws.evaluate(closed.jaxpr, closed.consts, [a])
    solved: list = []
    for i, row in enumerate(np.eye(size, dtype=int).astype(object)):
        solved.append(row + sum((a[i, j] * solved[j] for j in range(i)), np.zeros_like(row)))
    laws._equal("the doubling's inverse", inverse, np.asarray(solved, dtype=object))
    overlaps = jnp.tril(jnp.full((size, size), 0.5), -1)
    seed = jnp.tril(jnp.ones_like(overlaps), -1)
    expected, = jax.vjp(recurrence_forms._doubled, overlaps)[1](seed)
    actual, = jax.vjp(recurrence_forms._lowered, overlaps)[1](seed)
    np.testing.assert_array_equal(actual, expected)
