"""A coupled pair's chunk forms derived from its token update (`dew.algebra.coupled_scan`, `scan.Scan` of a
pair state): Momentum DeltaNet's memory and momentum, stated token by token, walked in chunks through the
derived step and outputs and held to the float64 truth (check 1) against the token-by-token scan, one
sequence and packed documents' resets; and pairs no coupled form holds, or whose ranges no declaration
bounds, refused."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.algebra import SATURATION, scan
from dew.algebra.forms import Refused
from dew.nn.kernels.recurrence_coupled import declaration

TOKENS, STATE, WIDTH, CHUNK = 96, 16, 8, 32

DECLARED = declaration(1.0, STATE, WIDTH, jnp.float32, reset=True, bound=1.0)
"""Momentum DeltaNet's pair as the chunked op declares it (`recurrence_coupled.declaration`): the error of the
erase key's read of the memory gathered into the momentum, the memory stepping along it, packed documents'
resets marked."""
OPERANDS = tuple(DECLARED.operands)


def step(pair, token):
    """One token of the declared update and its readout, a document's first entering a zero pair."""
    *operands, first = token
    named = dict(zip(OPERANDS, operands, strict=False))
    pair = DECLARED.update(tuple(jnp.where(first, 0.0, s) for s in pair), **named)
    return pair, DECLARED.readout(pair, **named)


def tokenwise(*tokens):
    """The recurrence token by token (`lax.scan`): its outputs and the final pair `[2, STATE, WIDTH]`."""
    zero = jnp.zeros((STATE, WIDTH), tokens[0].dtype)
    final, outputs = jax.lax.scan(step, (zero, zero), tokens)
    return outputs, jnp.stack(final)


def draws(packed: bool):
    """A seed's tokens as fla's layer forms them (unit queries, keys and erase keys; log decays `log sigmoid`
    of normals, the memory's near one; strengths a sigmoid's), and each document's first token where
    `packed` (the first among them)."""
    def draw(seed):
        rng = np.random.default_rng([1454, seed])
        q, k, p = (x / np.linalg.norm(x, axis=-1, keepdims=True)
                   for x in (rng.standard_normal((TOKENS, STATE)) for _ in range(3)))
        v = rng.standard_normal((TOKENS, WIDTH))
        log_alpha = -np.logaddexp(0.0, -(rng.standard_normal(TOKENS) + 3.0))
        log_mu = -np.logaddexp(0.0, -(rng.standard_normal(TOKENS) + 1.0))
        beta = 1.0 / (1.0 + np.exp(-rng.standard_normal(TOKENS)))
        reset = np.zeros(TOKENS, bool)
        if packed:
            reset[[0, 17, 40, 63]] = True
        return (*(jnp.asarray(x, jnp.float32) for x in (q, k, v, log_alpha, beta, p, log_mu)),
                jnp.asarray(reset))
    return draw


def walked(forms):
    """`forms`' chunk outputs and steps over every chunk in order from a zero pair, finished."""
    def derived(*tokens):
        values = dict(zip(OPERANDS, tokens, strict=True))
        state, outputs = forms.init({}), []
        for index in range(TOKENS // CHUNK):
            chunk = {name: value[index * CHUNK:(index + 1) * CHUNK] for name, value in values.items()}
            prepared = forms.prepare(chunk)
            leaving, kept = forms.step(state, prepared)
            outputs.append(forms.mapped(prepared, state, kept))
            state = leaving
        return jnp.concatenate(outputs), forms.finish(state, values)

    return derived


@pytest.mark.parametrize("packed", [False, True], ids=["one sequence", "packed"])
def test_a_coupled_pairs_derived_chunks_compute_its_token_scan(packed):
    """Momentum DeltaNet's pair walked in chunks of its derived forms: its outputs and final memory and
    momentum on par with the token-by-token scan against the float64 truth (check 1), one sequence and
    packed documents, each document's first token reading neither state before it."""
    forms = scan.derive_scan(DECLARED, saturation=SATURATION)
    assert_as_exact(jax.jit(walked(forms)), jax.jit(tokenwise), draws(packed),
                    f"coupled momentum chunks, packed {packed}", seeds=16)


@pytest.mark.parametrize("coupled", [False, True], ids=["single", "coupled"])
@pytest.mark.parametrize("weak_first", [False, True], ids=["strong-first", "weak-first"])
def test_scan_reader_preserves_weak_scalar_promotion(coupled, weak_first):
    # A weak gain multiplies in the query's bfloat16; a strong float32 gain widens the query first.
    base = declaration(1.0, 1, 1, jnp.float32, reset=False, bound=1.0)
    state = base.state if coupled else base.state[0]

    def update(h, gain, **xs):
        del gain
        if coupled:
            return base.update(h, **xs)
        return jnp.exp(xs["g"]) * h + xs["k"][:, None] * xs["v"][None, :]

    def readout(h, q, gain, **unused):
        factor = q * gain
        reader = factor.astype(jnp.float32) + jnp.exp2(factor).astype(jnp.float32)
        return reader @ (h[0] if coupled else h)

    spec = dataclasses.replace(base, state=state, operands={**base.operands, "gain": ()},
                               update=update, readout=readout)
    forms = scan.derive_scan(spec, saturation=SATURATION)
    tokens = {"q": jnp.full((2, 1), 3, jnp.bfloat16), "k": jnp.ones((2, 1)), "v": jnp.ones((2, 1)),
              "g": jnp.zeros(2), "mu": jnp.zeros(2), "beta": jnp.ones(2), "p": jnp.zeros((2, 1))}
    initial = forms.init({})
    pair = tuple(initial[1]) if coupled else initial[1]

    def check(gain):
        def step(h, token):
            h = update(h, gain, **token)
            return h, readout(h, gain=gain, **token)

        _, expected = jax.lax.scan(step, pair, tokens)
        chunk = {**tokens, "gain": gain}
        prepared = forms.prepare(chunk)
        _, kept = forms.step(initial, prepared)
        np.testing.assert_array_equal(forms.mapped(prepared, initial, kept), expected)
        np.testing.assert_array_equal(forms.replay(chunk, initial[1])[0], expected)

    with jax.enable_x64(new_val=False):
        weak, strong = jnp.asarray(0.2), jnp.float32(0.2)
        for gain in ((weak, strong) if weak_first else (strong, weak)):
            check(gain)


@pytest.mark.parametrize("expanded", [False, True], ids=["singleton-axes", "broadcast-matrix"])
def test_laid_write_factors_round_before_the_outer_product(expanded):
    def update(h, k, v, g, gain):
        left, right = k[:, None], v[None, :]
        if expanded:
            left, right = jnp.broadcast_arrays(left, right)
        return jnp.exp(g) * h + (left * gain) * (right * gain)

    def readout(h, k, v, g, gain):
        del v, g, gain
        return k.astype(jnp.float32) @ h

    axes = {"k": ("time", "key"), "v": ("time", "value"), "g": ("time",), "gain": ()}
    spec = scan.Scan(update, readout, axes, walked="time", state=((2, 3), jnp.float32))
    forms = scan.derive_scan(spec, saturation=SATURATION)
    keys, values = (jnp.asarray([row], jnp.bfloat16) for row in ([3, 0], [0, 6, 3]))
    with jax.enable_x64(new_val=False):
        gain = jnp.asarray(1 / 3)
        tokens = {"k": keys, "v": values, "g": jnp.zeros(1, jnp.bfloat16), "gain": gain}
        state = forms.init({})
        expected = update(state[1], keys[0], values[0], tokens["g"][0], gain)
        prepared = forms.prepare(tokens)
        leaving, _ = forms.step(state, prepared)
        np.testing.assert_array_equal(leaving[1], expected)
        np.testing.assert_array_equal(forms.replay(tokens, state[1])[1], expected)


def test_coupled_chunk_checks_its_length_after_a_short_chunk_with_the_same_token_types():
    spec = declaration(1.0, STATE, WIDTH, jnp.float32, reset=False, bound=2.0 ** 120)
    forms = scan.derive_scan(spec, saturation=SATURATION)
    tokens = dict(zip(spec.operands, draws(packed=False)(0)[:-1], strict=True))
    h = forms.init({})[1]
    # The bound on the sum grows with length even when the same token program serves both.
    forms.replay({name: value[:2] for name, value in tokens.items()}, h)
    with pytest.raises(Refused):
        forms.replay({name: jnp.concatenate([value] * 4) for name, value in tokens.items()}, h)


def test_a_coupled_chunks_replay_is_its_token_scan():
    """A chunk's replay (`Derived.replay`, the adjoint's walk) from an entering pair: each output and the pair
    leaving it the token-by-token scan's from that pair, bit for bit."""
    forms = scan.derive_scan(DECLARED, saturation=SATURATION)
    tokens = draws(packed=True)(0)
    entering = jnp.asarray(np.random.default_rng(3).standard_normal((2, STATE, WIDTH)), jnp.float32)
    chunk = {name: value[:CHUNK] for name, value in zip(OPERANDS, tokens, strict=True)}
    outputs, leaving = forms.replay(chunk, entering)
    pair, expected = jax.lax.scan(step, tuple(entering), tuple(chunk.values()))
    np.testing.assert_array_equal(np.asarray(outputs), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(leaving), np.asarray(jnp.stack(pair)))


@pytest.mark.parametrize("large", ["reader", "memory"])
def test_a_coupled_subnormal_reader_keeps_memory_momentum_and_local_updates(large):
    spec = declaration(np.float32(2.0 ** -128), 2, 1, jnp.float32, reset=False, bound=1.0)
    forms = scan.derive_scan(spec, saturation=SATURATION)
    huge = np.float32(2.0 ** 127)
    q = np.asarray([[0, 0], [huge if large == "reader" else 1, 0]], np.float32)
    h0 = 1 if large == "reader" else huge
    pair = np.asarray([[[h0], [0]], [[-0.25], [0]]], np.float32)
    keys = np.asarray([[1, 0], [0, 0]], np.float32)
    values = np.asarray([[0.5], [0]], np.float32)
    ct = np.asarray([[0], [2.0 ** 126]], np.float32)

    @jax.jit
    def run(q, memory, keys, values, ct):
        z = jnp.zeros(2, q.dtype)
        tokens = {"q": q, "k": keys, "v": values, "g": z, "beta": jnp.ones_like(z),
                  "p": jnp.zeros_like(keys), "mu": z}
        state = (z, memory)
        prepared = forms.prepare(tokens)
        final, kept = forms.step(state, prepared)
        mapped = forms.mapped(prepared, state, kept)
        replayed, walked = forms.replay(tokens, memory)
        d_state, d_tokens = forms.backward(tokens, state, jnp.zeros_like(final[1]), ct)
        return mapped, replayed, final[1], walked, d_state, d_tokens["q"]

    mapped, replayed, final, walked, d_state, dq = run(q, pair, keys, values, ct)
    # The initial momentum plus the first write is -0.75, which both updates subtract from h.
    last = np.float32(np.float64(h0) + 1.5)
    wanted = np.asarray([[0], [np.float64(q[1, 0]) * float(last) * 2.0 ** -128]], np.float32)
    np.testing.assert_array_equal(mapped, wanted)
    np.testing.assert_array_equal(replayed, wanted)
    np.testing.assert_array_equal(final, [[[last], [0]], [[-0.75], [0]]])
    np.testing.assert_array_equal(walked, final)
    np.testing.assert_array_equal(d_state, [[[q[1, 0] * 0.25], [0]], [[-q[1, 0] * 0.5], [0]]])
    np.testing.assert_array_equal(dq, [[0, 0], [last * 0.25, 0]])


@pytest.mark.parametrize("batched", [False, True], ids=["one chunk", "mapped chunks"])
def test_a_coupled_chunk_keeps_its_local_score_unlanded_until_the_state_read(batched):
    spec = declaration(1.0, 2, 1, jnp.float32, reset=False, bound=1.0)
    forms = scan.derive_scan(spec, saturation=SATURATION)
    q = np.asarray([[0, 0], [2.0 ** 127, 2.0 ** 127]], np.float32)
    k = np.asarray([[2, -2], [0, 0]], np.float32)
    v = np.asarray([[0.125], [0]], np.float32)
    z = np.zeros(2, np.float32)

    def run(q, k, v, z):
        tokens = {"q": q, "k": k, "v": v, "g": z, "beta": jnp.ones_like(z), "p": jnp.zeros_like(k), "mu": z}
        state = forms.init({})
        prepared = forms.prepare(tokens)
        end, held = forms.step(state, prepared)
        out = forms.mapped(prepared, state, held)
        read, _ = forms.replay(tokens, state[1])
        cotangent = jnp.asarray([[0.], [1.]], out.dtype)
        _, gradient = forms.backward(tokens, state, jnp.zeros_like(end[1]), cotangent)
        return out, read, gradient["q"]

    # The same momentum enters both tokens' unit-weight memory updates. The resulting products
    # are 2^127 times ±0.5, not q times the bare key (±2^128).
    state = (k[0].astype(np.float64) * (2 * float(v[0, 0])))[:, None]
    if batched:
        q = np.stack((q, np.asarray([[0, 0], [3, 1]], q.dtype)))
        run = jax.vmap(run, in_axes=(0, None, None, None))
    out, replayed, adjoint = jax.jit(run)(q, k, v, z)
    expected = q.astype(np.float64) @ state
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(replayed, expected)
    derivative = np.asarray([[0, 0], [0.5, -0.5]], np.float32)
    np.testing.assert_array_equal(adjoint, np.broadcast_to(derivative, q.shape))


def uncoupled(pair, q, k, v, g, beta, p, mu):
    """A pair whose memory steps along the momentum entering the token, not the one it leaves: no coupled
    form's."""
    del q
    h, m = pair
    return jnp.exp(g) * h - beta * m, jnp.exp(mu) * m + k[:, None] * (p @ h - v)[None, :]


def per_key(pair, q, k, v, g, beta, p, mu):
    """The declared update with each key's own memory decay."""
    del q
    h, m = pair
    m = jnp.exp(mu) * m + k[:, None] * (p @ h - v)[None, :]
    return jnp.exp(g * k)[:, None] * h - beta * m, m


@pytest.mark.parametrize(("declared", "why"), [
    (dataclasses.replace(DECLARED, update=uncoupled), "no coupled form"),
    (dataclasses.replace(DECLARED, update=per_key), "a key's own decay"),
    (dataclasses.replace(DECLARED, ranges={}), "no declared ranges")],
    ids=["uncoupled", "per-key decay", "unranged"])
def test_a_pair_no_coupled_form_holds_is_refused(declared, why):
    """A pair whose update is not the coupled form (its memory stepping along the momentum entering the
    token), whose decay is a key's own, or whose decays and weight no declared range bounds is refused when
    its chunk is prepared, never walked token by token in its place."""
    del why
    forms = scan.derive_scan(declared, saturation=SATURATION)
    chunk = {name: value[:CHUNK] for name, value in zip(OPERANDS, draws(packed=False)(0), strict=True)}
    with pytest.raises(Refused):
        forms.prepare(chunk)


def test_a_state_of_no_rank_is_refused_named():
    """A single state of rank zero, no keys by values, is refused, named, as any rank but two is."""
    declared = scan.Scan(lambda h, x: h + x, lambda h, x: h, {"x": ("time",)}, walked="time",
                         state=((), jnp.float32))
    with pytest.raises(Refused):
        scan.derive_scan(declared, saturation=SATURATION)


def test_a_float32_pairs_walk_over_float64_tokens_carries_it_wide():
    """ReviewMomentum1454's x64 case: a pair declared float32 replayed token by token (`Derived.replay`) and
    differentiated (`Derived.backward`) over float64 tokens carries the pair in float64, its outputs and the
    pair leaving it float64 and the entering pair's cotangent its own float32, where a carry typed as the
    entering float32 pair failed the scan."""
    with jax.enable_x64(new_val=True):
        forms = scan.derive_scan(DECLARED, saturation=SATURATION)
        tokens = draws(packed=True)(0)
        chunk = {name: value[:CHUNK].astype(jnp.float64) if jnp.issubdtype(value.dtype, jnp.floating)
                 else value[:CHUNK] for name, value in zip(OPERANDS, tokens, strict=True)}
        entering = jnp.zeros((2, STATE, WIDTH), jnp.float32)
        outputs, leaving = forms.replay(chunk, entering)
        cotangents = jnp.ones_like(leaving), jnp.ones_like(outputs)
        d_entering, _ = forms.backward(chunk, (None, entering), *cotangents)
    assert (outputs.dtype, leaving.dtype, d_entering.dtype) == (jnp.float64, jnp.float64, jnp.float32)


def exp2_pair(pair, q, k, v, g, beta, p, mu):
    """The declared update with base-2 decays (`exp2`), its erase key's read an einsum's."""
    del q
    h, m = pair
    m = jnp.exp2(mu) * m + k[:, None] * (jnp.einsum('k,kv->v', p, h) - v)[None, :]
    return jnp.exp2(g) * h - beta * m, m


def test_a_replays_decay_beneath_float32s_least_normal_keeps_its_product_and_derivative():
    """ReviewMomentum1454's replay: a memory of 2^100 decayed by 2^-130 in one token (base 2, no write):
    the replay's memory leaving the token is 2^-30 and its derivative in the decay's exponent ln 2 2^-30,
    each exactly, where the decay landed alone beneath the least normal flushed both to zero."""
    declared = dataclasses.replace(DECLARED, update=exp2_pair)
    forms = scan.derive_scan(declared, saturation=SATURATION)
    one = {name: value[:1] for name, value in zip(OPERANDS, draws(packed=False)(0), strict=True)}
    one.update(g=jnp.full((1,), -130.0, jnp.float32), mu=jnp.zeros((1,), jnp.float32),
               beta=jnp.zeros((1,), jnp.float32), k=jnp.zeros_like(one["k"]))
    entering = jnp.zeros((2, STATE, WIDTH), jnp.float32).at[0, 0, 0].set(2.0 ** 100)

    def leaving(g):
        return forms.replay({**one, "g": g}, entering)[1][0, 0, 0]

    value, slope = jax.value_and_grad(leaving)(one["g"])
    assert (float(value), float(slope[0])) == (2.0 ** -30, float(np.float32(np.log(2.0))) * 2.0 ** -30)


def test_a_pair_takes_float64_decays_beside_float32_operands():
    """ReviewMomentum1454's mixed widths: under x64 a pair's chunk forms and replay over float64 log decays
    beside float32 keys, values and gates walk and replay their chunks, their outputs and the pairs their
    walks carry float64 (the final pair the declared float32's, `Derived.finish`), where the decayed sums'
    carries typed as the gates' float32 refused the scan."""
    with jax.enable_x64(new_val=True):
        forms = scan.derive_scan(DECLARED, saturation=SATURATION)
        tokens = dict(zip(OPERANDS, draws(packed=True)(0), strict=True))
        tokens.update(g=tokens["g"].astype(jnp.float64), mu=tokens["mu"].astype(jnp.float64))
        outputs, final = walked(forms)(*tokens.values())
        replayed, leaving = forms.replay({name: value[:CHUNK] for name, value in tokens.items()},
                                         jnp.zeros((2, STATE, WIDTH), jnp.float32))
    assert [x.dtype for x in (outputs, replayed, leaving, final)] == [jnp.float64] * 3 + [jnp.float32]
