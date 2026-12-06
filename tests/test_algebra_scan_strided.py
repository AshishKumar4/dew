"""Strided-readout chunk forms (`dew.algebra.scan.Scan.readout_stride > 1`, row 9715): DeltaProduct
(`substeps > 1`, scalar and per-key decays) and untied-erase (`stride=2`) updates that step `stride` times per
logical token while emitting `T // stride` outputs, consuming `T // stride` readout operands and cotangents,
issuing rectangular `(T // stride, ...)` readout matmuls, preserving update-space `SUB` per-key factorization
boundaries, handling declared resets and unused walked operands cleanly, and preserving update-space forked
`window` / `walked` hook indices."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact
from test_algebra_scan import GATED, KEY, VALUE, gated_delta, gated_draw, gated_readout

from dew.algebra import SATURATION, scan


@pytest.mark.parametrize(("stride", "origin", "through"), [
    (2, 2, 21), (3, 3, 20), (3, 2, 21),
], ids=["s2-aligned", "s3-aligned", "s3-offstride"])
def test_strided_readout_window_and_forked_hooks_match_unstrided(stride, origin, through):
    """Forked document segments (`prepare(chunk, window=(origin, through))`, `replay` and `backward` with
    `walked` hooks) under `readout_stride > 1`, including a declared `reset` operand (`_unreset`) and
    off-stride boundaries, keep update-space indices while emitting and differentiating `T // stride` rows."""
    chunk = 24
    readouts = chunk // stride
    names = tuple(GATED)
    ops_reset = {**GATED, "first": ("time",)}
    declared = scan.Scan(gated_delta, gated_readout, ops_reset, walked="time",
                         state=((KEY, VALUE), jnp.float32), reset="first", readout_stride=stride)
    forms_full = scan.derive_scan(dataclasses.replace(declared, readout_stride=1), saturation=SATURATION)
    forms_strided = scan.derive_scan(declared, saturation=SATURATION)
    first_mask = jnp.zeros((chunk,), bool).at[origin].set(True)

    def window_draw(seed):
        rng = np.random.default_rng([97151, stride, origin, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (*parts, jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32))

    def strided_window(*xs):
        *parts, h0 = xs
        chunk_map = {**dict(zip(names, parts, strict=True)), "first": first_mask}
        strided_map = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
        st0 = (jnp.zeros((KEY,), h0.dtype), h0)
        prep = forms_strided.prepare(strided_map, window=(origin, through))
        out = forms_strided.mapped(prep, st0)
        assert out.shape == (readouts, VALUE)
        return out, forms_strided.step(st0, prep)[0][1]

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
        chunk_map = {**dict(zip(names, parts, strict=True)), "first": first_mask}
        carried0 = (slot, jnp.zeros_like(slot))
        if strided:
            fed = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
            d_out = d_out_s
        else:
            fed = chunk_map
            d_out = jnp.zeros((chunk, VALUE), d_out_s.dtype).at[stride - 1::stride].set(d_out_s)
        out, h, own = forms.replay(fed, h0, (before, after, carried0))
        dh, dops, down = forms.backward(
            fed, (None, h0), d_h, d_out, (before, after, carried0, (jnp.zeros_like(slot), d_slot)))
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
    """A walk's `before` hook takes a token's operands and returns those the token uses (`scan._replayed`):
    under `readout_stride > 1` an emitting row's readout-only query is among them, so a hook that rescales
    the query rescales that row's readout and its cotangent, as the unstrided replay's does; and a hook that
    takes a declared reset's flag (a document's memory loaded where it starts, the replay's own reset off)
    returns the row's operands without it, at a substep and at an emitting row alike."""
    chunk = 12
    readouts = chunk // stride
    names = tuple(GATED)
    declared = scan.Scan(gated_delta, gated_readout, {**GATED, "first": ("time",)}, walked="time",
                         state=((KEY, VALUE), jnp.float32), reset="first", readout_stride=stride)
    forms_full = scan.derive_scan(dataclasses.replace(declared, readout_stride=1), saturation=SATURATION)
    forms_strided = scan.derive_scan(declared, saturation=SATURATION)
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
        chunk_map = {**dict(zip(names, parts, strict=True)), "first": first}
        if strided:
            fed, d_out = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}, d_out_s
        else:
            fed = chunk_map
            d_out = jnp.zeros((chunk, VALUE), d_out_s.dtype).at[stride - 1::stride].set(d_out_s)
        out, _, _ = forms.replay(fed, h0, (before, after, memory))
        _, dops, _ = forms.backward(fed, (None, h0), jnp.zeros_like(h0), d_out,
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
