"""A recurrence's chunk forms derived from its token update (`dew.algebra.scan`, docs/design/algebra.md §6.9):
Mamba-2's state-space dual (a scalar decay, a rank-one input, a contraction readout and a skip), the gated
delta rule (a decayed, corrected state: the compact WY form) and Kimi's delta attention (its decay each key's
own), each stated token by token, walked in chunks
through its derived step and outputs (and Mamba-2's two walks merged), each held to the float64 truth
(check 1) against the token-by-token scan, with packed documents' resets too (`Scan.reset`), across which no
gradient flows; and updates no chunk form here holds, refused."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.algebra import SATURATION, scan
from dew.nn.kernels import generation

TOKENS, STATE, WIDTH, CHUNK = 128, 16, 32, 32


def update(h, x, dt, B, C, rate, skip):
    """Mamba-2's token update: the state decayed by exp(dt * rate), plus B (x) x dt."""
    del C, skip
    return jnp.exp(dt * rate) * h + B[:, None] * (x * dt)[None, :]


def readout(h, x, dt, B, C, rate, skip):
    """The token's output: C contracted with the state, plus the skip of its input."""
    del dt, B, rate
    return C @ h + skip * x


OPERANDS = {"x": ("time", "width"), "dt": ("time",), "B": ("time", "state"), "C": ("time", "state"),
            "rate": (), "skip": ()}
DECLARED = scan.Scan(update, readout, OPERANDS, walked="time", state=((STATE, WIDTH), jnp.float32))


def tokenwise(x, dt, B, C, reads: str = "after", group: int = 1):
    """The recurrence token by token (`lax.scan`), its outputs and final state, each token reading the state
    after it or entering it (`reads`, `Scan.reads`: RWKV-6's, before its decay and its write), or after its
    decay apart from every write of its `group` (Mamba-3's ranks: the state its group entered, decayed by
    each of the group's tokens up to it)."""
    def one(carry, token):
        h, held, index = carry
        x_t, dt_t, B_t, C_t = token
        entering = h
        after = update(h, x_t, dt_t, B_t, C_t, RATE, SKIP)
        held = jnp.exp(dt_t * RATE) * jnp.where(index % group == 0, h, held)
        read = {"before": entering, "after": after, "apart": held}[reads]
        return (after, held, index + 1), readout(read, x_t, dt_t, B_t, C_t, RATE, SKIP)

    zero = jnp.zeros((STATE, WIDTH), x.dtype)
    (final, _, _), outputs = jax.lax.scan(one, (zero, zero, 0), (x, dt, B, C))
    return outputs, final


RATE, SKIP = -0.7, 0.3


def draw(seed):
    """Inputs of a token's scale, its steps spanning three decades so some decays reach near zero."""
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.standard_normal((TOKENS, WIDTH)), jnp.float32),
            jnp.asarray(10.0 ** rng.uniform(-3, 0, TOKENS), jnp.float32),
            jnp.asarray(rng.standard_normal((TOKENS, STATE)) / np.sqrt(STATE), jnp.float32),
            jnp.asarray(rng.standard_normal((TOKENS, STATE)) / np.sqrt(STATE), jnp.float32))


def stepped_at(tokens: slice, step: float, doc: str):
    """`draw`'s inputs with the steps of `tokens` set to `step`, a draw `doc` states."""
    def drawn(seed):
        x, dt, B, C = draw(seed)
        return x, dt.at[tokens].set(step), B, C

    drawn.__doc__ = doc
    return drawn


vanishing_draw = stepped_at(slice(3, None, 8), 2e3, """`draw`'s inputs, every eighth token's step so long its
decay vanishes in float32 (`e^-1400`), with no reset: the state it reads entering it is whole, the one it
leaves its own write alone.""")


def operands(x, dt, B, C) -> dict:
    return {"x": x, "dt": dt, "B": B, "C": C, "rate": jnp.float32(RATE), "skip": jnp.float32(SKIP)}


def chunk_of(values: dict, index: int, axes: dict = OPERANDS, chunk: int = CHUNK) -> dict:
    tokens = slice(index * chunk, (index + 1) * chunk)
    return {name: value[tokens] if axes[name][:1] == ("time",) else value
            for name, value in values.items()}


def stacked_chunks(chunked, values, chunks):
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *(chunked(values, index) for index in chunks))


def walk(forms, values, chunks: range, state, axes: dict = OPERANDS, size: int = CHUNK):
    transition = isinstance(state, scan.Walk) and state.transfer is not None
    stacked = stacked_chunks(functools.partial(chunk_of, axes=axes, chunk=size), values, chunks)

    def one(state, chunk):
        prepared = forms.prepare(chunk, transition=transition)
        return forms.step(state, prepared)[0], forms.mapped(prepared, state)

    if isinstance(state, scan.Walk) and state.across is None and "e" in values:
        # The first two-sided chunk installs the optional value-decay carry from a one-sided start.
        first = jax.tree.map(lambda value: value[0], stacked)
        state, head = one(state, first)
        if len(chunks) == 1:
            return head[None], state
        state, tail = jax.lax.scan(one, state, jax.tree.map(lambda value: value[1:], stacked))
        return jnp.concatenate((head[None], tail)), state
    state, outputs = jax.lax.scan(one, state, stacked)
    return outputs, state


"""The SSD's walks each token reading the state after it or entering it (`Scan.reads`, RWKV-6's), over
`draw`'s inputs, and reading before over `vanishing_draw`'s, a decay vanishing at a token with no reset; and
each reading after its decay apart from its group's writes, a group of one, Mamba-3's ranks of two, four
tokens, and two over vanishing decays."""


def squared(h, x, dt, B, C, rate, skip):
    del C, skip
    return jnp.exp(dt * rate) * h * h + B[:, None] * x[None, :]


def gated_delta(h, q, k, v, g, beta, exponential=jnp.exp):
    """The gated delta rule: the state decayed and its key's old value corrected toward the new one,
    `h = exp(g) (h - beta k (k^T h)) + beta k v^T`, its decay `exponential(g)` (`jnp.exp2`: in base 2, fla's
    gates)."""
    del q
    return exponential(g) * (h - beta * k[:, None] * (k @ h)[None, :]) + beta * k[:, None] * v[None, :]


def gated_readout(h, q, k, v, g, beta):
    del k, v, g, beta
    return (q @ h) * q.shape[-1] ** -0.5


KEY, VALUE = 16, 32
GATED = {"q": ("time", "key"), "k": ("time", "key"), "v": ("time", "value"), "g": ("time",),
         "beta": ("time",)}


def gated_draw(seed, *, key: int = KEY, value: int = VALUE):
    """Unit keys (a correction of strength beta < 1 stays a contraction), decays to 1e-3 a token, `key` keys
    and `value` values wide."""
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((TOKENS, key))
    return (jnp.asarray(rng.standard_normal((TOKENS, key)), jnp.float32),
            jnp.asarray(k / np.linalg.norm(k, axis=-1, keepdims=True), jnp.float32),
            jnp.asarray(rng.standard_normal((TOKENS, value)), jnp.float32),
            jnp.asarray(-(10.0 ** rng.uniform(-3, 0, TOKENS)), jnp.float32),
            jnp.asarray(rng.uniform(0.05, 0.95, TOKENS), jnp.float32))


def gated_tokenwise(update_fn, reads: str = "after", readout_fn=gated_readout):
    """A gated rule `update_fn` token by token, its outputs and final state, each token reading the state
    (`readout_fn`) after its update or, `reads` "apart", after its decay before its own write (`Scan.reads`
    at a group of one: `exp(g) h`, each key's row by its own decay where `g` is a key's)."""
    def run(q, k, v, g, beta):
        def one(h, token):
            decayed = jnp.reshape(jnp.exp(token[3]), (-1, 1)) * h
            h = update_fn(h, *token)
            return h, readout_fn(h if reads == "after" else decayed, *token)

        final, outputs = jax.lax.scan(one, jnp.zeros((k.shape[-1], v.shape[-1]), q.dtype), (q, k, v, g, beta))
        return outputs, final

    return run


def kimi_delta(h, q, k, v, g, beta):
    """Kimi's delta attention: each key's row decayed by its own gate, then the key's old value corrected,
    `h = (I - beta k k^T) diag(exp(g)) h + beta k v^T`."""
    del q
    decayed = jnp.exp(g)[:, None] * h
    return decayed - beta * k[:, None] * (k @ decayed)[None, :] + beta * k[:, None] * v[None, :]


def delta_before(h, q, k, v, g, beta):
    """The delta rule correcting the state a token enters, before its decay (RWKV7's erase read):
    `h = D h + beta k (v - k^T h)^T`, `D = exp(g)` a scalar's or each key's."""
    del q
    return jnp.reshape(jnp.exp(g), (-1, 1)) * h + beta * jnp.outer(k, v - k @ h)


KIMI = {**GATED, "g": ("time", "key")}


def kimi_draw(seed):
    """As `gated_draw`, each key's decay its own, down to 1e-3 a token."""
    q, k, v, _, beta = gated_draw(seed)
    rng = np.random.default_rng(seed + 1)
    return q, k, v, jnp.asarray(-(10.0 ** rng.uniform(-3, 0, (TOKENS, KEY))), jnp.float32), beta


def rwkv_erase(h, q, k, v, g, beta, a, c):
    """RWKV7's token: the state decayed, erased along its own vector `a` by its read `c^T h` of the state the
    token enters, and written: `h = D h + a (c^T h)^T + beta k v^T`, `D = exp(g)` a scalar's or each key's."""
    del q
    return jnp.reshape(jnp.exp(g), (-1, 1)) * h + jnp.outer(a, c @ h) + beta * jnp.outer(k, v)


def rwkv_readout(h, q, k, v, g, beta, a, c):
    del k, v, g, beta, a, c
    return (q @ h) * KEY ** -0.5


RWKV = {**GATED, "a": ("time", "key"), "c": ("time", "key")}
"""RWKV7's operands: `GATED`'s and its erase's vector `a` and read `c`."""

RWKV_KEYED = {**RWKV, "g": ("time", "key")}


def rwkv_draw(seed, per_key: bool = False):
    """`gated_draw`'s (`kimi_draw`'s where `per_key`) and an erase of unit vectors' own: `c = -kk`, `a = kk
    alpha`, `alpha` up to 1/2, each token's erase a contraction."""
    q, k, v, g, beta = (kimi_draw if per_key else gated_draw)(seed)
    rng = np.random.default_rng([seed, 9670])
    kk = rng.standard_normal((TOKENS, KEY))
    kk /= np.linalg.norm(kk, axis=-1, keepdims=True)
    alpha = rng.uniform(0.0, 0.5, (TOKENS, 1))
    return q, k, v, g, beta, jnp.asarray(kk * alpha, jnp.float32), jnp.asarray(-kk, jnp.float32)


VANISHED = -200.0
"""A log decay that vanishes alone (`exp(-200)`, zero in float32), no document's start."""

"""A gate saturated at a document's start's own exponent (`scan.RESET_DECAY`), no document's start: RWKV7's
`-exp(x)` past it at `x` of about 9.2."""


def scanned(update_fn, readout_fn):
    """`update_fn`'s token scan, each token reading the state after it (`readout_fn`), from the state given
    after its operands: its outputs and final state."""
    def run(*xs):
        *tokens, h0 = xs

        def one(h, token):
            h = update_fn(h, *token)
            return h, readout_fn(h, *token)

        final, outputs = jax.lax.scan(one, h0, tuple(tokens))
        return outputs, final

    return run


def gated_walk(forms, axes: dict, size: int = CHUNK):
    """`forms`' chunks of `size` tokens walked over a gated rule's operands (`axes`, `GATED`'s or `KIMI`'s)
    from a zero state: the outputs and the final state, as `gated_tokenwise` gives them."""
    def walked(q, k, v, g, beta):
        values = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
        outputs, state = walk(forms, values, range(TOKENS // size), forms.init({}), axes, size)
        return jnp.concatenate(outputs), forms.finish(state, values)

    return walked


@pytest.mark.parametrize(("update_fn", "operands", "draw_fn"), [
    (gated_delta, GATED, gated_draw), (kimi_delta, KIMI, kimi_draw)], ids=["gated_delta", "kimi_delta"])
def test_two_delta_rule_walks_merged_give_the_final_state(update_fn, operands, draw_fn):
    """The gated delta rule's and Kimi's delta attention's tokens walked in two halves, the second from a zero
    state carrying its transfer (the corrections' keys-by-keys map of the state entering it), merged: the
    final state on par with the token-by-token scan's, against the float64 truth (check 1)."""
    forms = scan.derive_scan(scan.Scan(update_fn, gated_readout, operands, walked="time",
                                       state=((KEY, VALUE), jnp.float32)), saturation=SATURATION)
    half = TOKENS // CHUNK // 2

    def merged(q, k, v, g, beta):
        values = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
        states = [walk(forms, values, chunks, forms.init(chunk_of(values, 0, operands)), operands)[1]
                  for chunks in (range(half), range(half, 2 * half))]
        return forms.finish(forms.merge(*states, values), values)

    assert_as_exact(jax.jit(merged), jax.jit(lambda *xs: gated_tokenwise(update_fn)(*xs)[1]), draw_fn,
                    f"{update_fn.__name__} merged", seeds=16)


@pytest.mark.parametrize("target", ["sm86", "sm90"])
@pytest.mark.parametrize(("update_fn", "operands", "draw_fn"), [
    (gated_delta, GATED, gated_draw), (delta_before, GATED, gated_draw), (delta_before, KIMI, kimi_draw)],
    ids=["gated_delta", "before its decay, a head's", "before its decay, a key's"])
def test_a_chunk_form_any_target_extracts_computes_the_token_scan(update_fn, operands, draw_fn, target):
    """The gated delta rule's chunks, and the delta rule's correcting the state a token enters
    (`delta_before`, a decay a head's or each key's: the WY system's decays a token back), derived under an
    A10 (its step's latency unstated, so the token loop is priced at its work alone and extracted) and an
    H100 (WY's): on par with the token scan, outputs and final state, against the float64 truth (check
    1)."""
    with generation.assumed(target):
        forms = scan.derive_scan(scan.Scan(update_fn, gated_readout, operands, walked="time",
                                           state=((KEY, VALUE), jnp.float32)), saturation=SATURATION)
        assert_as_exact(jax.jit(gated_walk(forms, operands)), jax.jit(gated_tokenwise(update_fn)), draw_fn,
                        f"{update_fn.__name__} on {target}", seeds=8)


WIDE = 128
"""A production gated delta net's head: its keys' and its values' width (Qwen3.5's)."""

"""The chunk the delta rule's portable walk takes at that width (`recurrence_chunk.held_chunk`)."""


"""A scalar SSD's operands and their axes."""


def adjoint(forms, chunk_of_values, count: int):
    """A loss's gradient through the derived forms: the chunks walked forward from a zero state, or from
    `values`' "h0" where given, whose cotangent it returns too (each entering state kept), then back through
    each chunk's `backward`, the cotangents of the outputs and the final state the loss's (`COTANGENT`, a
    fixed draw)."""
    def run(values, cotangents):
        values = dict(values)
        entering = values.pop("h0", None)
        d_outputs, d_final = cotangents
        init = forms.init({})
        start = init if entering is None else (init[0], entering)
        chunks = stacked_chunks(chunk_of_values, values, range(count))
        d_chunks = d_outputs.reshape(count, CHUNK, *d_outputs.shape[1:])

        def forward(state, chunk):
            return forms.step(state, forms.prepare(chunk))[0], state

        def backward(d_state, operands):
            chunk, state, d_out = operands
            return forms.backward(chunk, state, d_state, d_out)

        _, states = jax.lax.scan(forward, start, chunks)
        d_state, grads = jax.lax.scan(backward, d_final, (chunks, states, d_chunks), reverse=True)
        # Scalar parameters were accumulated in reverse order, unlike token operands.
        found = {name: jnp.concatenate(grad) if grad.ndim > 1 else sum(grad[::-1])
                 for name, grad in grads.items()}
        return found if entering is None else {**found, "h0": d_state}

    return run


def gradient_of(tokenwise_fn, names):
    """The token scan's gradient of the same loss, each operand's."""
    def run(values, cotangents):
        _, pullback = jax.vjp(lambda *xs: tokenwise_fn(*xs), *[values[name] for name in names])
        return dict(zip(names, pullback(cotangents), strict=True))

    return run


def cotangents_of(seed, outputs_shape, state_shape):
    rng = np.random.default_rng(seed + 7)
    return (jnp.asarray(rng.standard_normal(outputs_shape), jnp.float32),
            jnp.asarray(rng.standard_normal(state_shape), jnp.float32))


def assert_adjoint(forms, tokenwise_fn, names: tuple[str, ...], chunked, draw_fn, shapes: tuple,
                   label: str, seeds: int = 16) -> None:
    """`forms`' chunk adjoint, walked back from each chunk's entering state (`chunked(values, index)` a
    chunk's operands): each of the token operands `names`' gradient on par with the token-by-token scan's
    (`tokenwise_fn` of them in order) against the float64 truth (check 1), over `draw_fn`'s draws and a fixed
    cotangent's of the outputs' and the final state's `shapes`."""
    derived = adjoint(forms, chunked, TOKENS // CHUNK)

    def draw_with_cotangents(seed):
        return (*draw_fn(seed), *cotangents_of(seed, *shapes))

    def as_derived(*drawn):
        grads = derived(dict(zip(names, drawn[:len(names)], strict=True)), drawn[len(names):])
        return tuple(grads[name] for name in names)

    def as_tokens(*drawn):
        values = dict(zip(names, drawn[:len(names)], strict=True))
        grads = gradient_of(tokenwise_fn, names)(values, drawn[len(names):])
        return tuple(grads[name] for name in names)

    assert_as_exact(jax.jit(as_derived), jax.jit(as_tokens), draw_with_cotangents, label, seeds=seeds)


def assert_delta_adjoint(forms, update_fn, draw_fn, label: str, seeds: int = 16,
                         reads: str = "after") -> None:
    """`forms`' chunk adjoint of the delta rule `update_fn`, on par with its token scan's, each token reading
    as `reads` (`gated_tokenwise`, `assert_adjoint`)."""
    assert_adjoint(forms, gated_tokenwise(update_fn, reads), ("q", "k", "v", "g", "beta"),
                   functools.partial(chunk_of, axes=GATED), draw_fn, ((TOKENS, VALUE), (KEY, VALUE)), label,
                   seeds)


"""The forms correcting the state a token enters: RWKV7's erase along its own vector (`rwkv_erase`, rank two,
`linear_scan.Affine.erased_before`) and the delta rule's along its write's (`delta_before`, rank one,
`Affine.corrected_before`), each its update, readout, operands (a head's decay, a key's) and draw."""


def pulled(run):
    """`run`'s value and its gradient along every primal under the cotangents drawn after them (the drawn
    operands, then the outputs' and the final state's cotangents)."""
    def ran(*drawn):
        value, pull = jax.vjp(run, *drawn[:-2])
        return value, pull(drawn[-2:])

    return ran


def pushed(run):
    """`run`'s value and its tangent along every primal (`jax.jvp`), the tangents drawn after them."""
    def ran(*drawn):
        half = len(drawn) // 2
        return jax.jvp(run, drawn[:half], drawn[half:])

    return ran


def values_readout(h, q, k, v, g, beta):
    """A read of the state along its values, `h q`, its query a value's."""
    del k, v, g, beta
    return h @ q


def valued(draw_fn):
    """`draw_fn`'s operands, its queries along the state's values."""
    def drawn(seed):
        q = np.random.default_rng([seed, 2]).standard_normal((TOKENS, VALUE))
        return jnp.asarray(q, jnp.float32), *draw_fn(seed)[1:]

    return drawn


def kimi_draw_float16(seed):
    """As `kimi_draw`, each key's decay's exponent in float16 (a narrow gate's own dtype)."""
    q, k, v, g, beta = kimi_draw(seed)
    return q, k, v, g.astype(jnp.float16), beta


RESETTING = {
    "ssd": (update, readout, OPERANDS, (STATE, WIDTH), draw, ("x", "dt", "B", "C"),
            {"rate": jnp.float32(RATE), "skip": jnp.float32(SKIP)}),
    "gated_delta": (gated_delta, gated_readout, GATED, (KEY, VALUE), gated_draw, tuple(GATED), {}),
    "gated_delta_base2": (functools.partial(gated_delta, exponential=jnp.exp2), gated_readout, GATED,
                          (KEY, VALUE), gated_draw, tuple(GATED), {}),
    "kimi_delta": (kimi_delta, gated_readout, KIMI, (KEY, VALUE), kimi_draw, tuple(GATED), {}),
    "kimi_delta_float16": (kimi_delta, gated_readout, KIMI, (KEY, VALUE), kimi_draw_float16, tuple(GATED),
                           {}),
    "delta_before": (delta_before, gated_readout, GATED, (KEY, VALUE), gated_draw, tuple(GATED), {}),
    "delta_before_per_key": (delta_before, gated_readout, KIMI, (KEY, VALUE), kimi_draw, tuple(GATED), {}),
    "rwkv7": (rwkv_erase, rwkv_readout, RWKV, (KEY, VALUE), rwkv_draw, tuple(RWKV), {}),
    "rwkv7_per_key": (rwkv_erase, rwkv_readout, RWKV_KEYED, (KEY, VALUE),
                      functools.partial(rwkv_draw, per_key=True), tuple(RWKV), {}),
}
"""Each rule a reset walk is derived for: its update and readout, operands, state, draw, token operands and
constants. A decay in base 2, and exponents in float16, whose partials' sum of several resets passes its
largest; corrections reading the state a token enters (`delta_before`), a reset's zero, through the decays
a token back."""


READING = {"after": "", "before": ", reading the state entering each token",
           "apart": ", reading apart from its group's writes"}
"""A reset site's label's suffix for where its tokens read the state (`Scan.reads`)."""


@functools.cache
def resetting(rule: str, reads: str = "after"):
    """`rule`'s chunk forms with a reset operand (`first`), each token reading the state after it or entering
    it (`reads`), its token scan whose state each reset token zeroes before its update, and each as a
    function of the resets and the token operands."""
    update_fn, readout_fn, declared, shape, _, names, constants = RESETTING[rule]
    operands = {**declared, "first": ("time",)}
    forms = scan.derive_scan(scan.Scan(update_fn, readout_fn, operands, walked="time",
                                       state=(shape, jnp.float32), reset="first", reads=reads),
                             saturation=SATURATION)

    def values(first, tokens):
        return {**dict(zip(names, tokens, strict=True)), **constants, "first": first}

    def chunked(given, index):
        return {name: value[index * CHUNK:(index + 1) * CHUNK] if operands[name][:1] == ("time",) else value
                for name, value in given.items()}

    def tokens_run(first, *tokens):
        def one(h, token):
            first_t, *xs = token
            named = {**dict(zip(names, xs, strict=True)), **constants}
            entering = jnp.where(first_t, jnp.zeros((), h.dtype), h)
            h = update_fn(entering, **named)
            return h, readout_fn(entering if reads == "before" else h, **named)

        final, outputs = jax.lax.scan(one, jnp.zeros(shape, tokens[0].dtype), (first, *tokens))
        return outputs, final

    return forms, values, chunked, tokens_run


def _cast(h, g, b, v, q):
    return jnp.exp(g) * h + b.astype(jnp.int32).astype(h.dtype)[:, None] * v[None, :]


def two_sided(h, q, k, v, g, e, beta, exponential=jnp.exp):
    """Two-sided GLA's token: the state decayed along its keys and its values, `exp(g)` each key's and
    `exp(e)` each value's, then written, `h = diag(exp(g)) h diag(exp(e)) + beta k v^T`; its decays
    `exponential`'s (`jnp.exp2`: in base 2, exact at integer exponents)."""
    del q
    return exponential(g)[:, None] * h * exponential(e)[None, :] + beta * k[:, None] * v[None, :]


def two_sided_readout(h, q, k, v, g, e, beta):
    del k, v, g, e, beta
    return (q @ h) * KEY ** -0.5


TWO_SIDED = {**{name: KIMI[name] for name in ("q", "k", "v", "g")}, "e": ("time", "value"), "beta": ("time",)}
"""Its operands in its update's order, as its draw gives them."""


TWO_SIDED_FORMS = scan.Scan(two_sided, two_sided_readout, TWO_SIDED, walked="time",
                            state=((KEY, VALUE), jnp.float32))

"""The targets each two-sided form is derived under and whether its extraction takes the token loop: an
H100's step latency prices its loop past the dual form, an A10's states none, its loop priced at its work."""


def gla(h, q, k, v, g, beta):
    """GLA's token: the state decayed along its keys alone, then written."""
    del q
    return jnp.exp(g)[:, None] * h + beta * k[:, None] * v[None, :]


DEPTHS = {"past the least normal": (2.0 ** 100, None), "past two normal factors": (2.0 ** 127, -58.375)}
"""The isolated write's size and its three gates (`isolated_draw`): about 2^100 through gates of -39 to -41
(`e^-120`, past fp32's least normal, row 9660), or about 2^127 through three of -58.375 (`e^-175.125`, past
two normal factors' reach of 2^-252, the decayed write about 1.5e-38, normal)."""


def isolated_draw(seed: int, side: str, merged: bool = False, depth: str = "past the least normal"):
    """Two-sided GLA's operands of one write (its key's where `side` is "keys", its value's where "values")
    and three gates on that side after it (`DEPTHS`' `depth`), every other write none and every other decay
    at most 1e-2 a token: the write decayed to a normal value, as the token scan keeps it, where each gate's
    span past the write alone is past fp32's least normal (row 9660), or past two normal factors' reach. The
    gated side's exponents multiples of 2^-10, so every span's sum is exact in fp32 and the decays' own
    rounding (an exponent of -120 rounded, `|x|` ulps of its decay) is no part of the witness. The write in
    chunk 1 and its readers in the chunks after it, or where `merged`, the write the first half's last token
    and its gates the second half's first tokens."""
    rng = np.random.default_rng([9660, seed])
    write = TOKENS // 2 - 1 if merged else CHUNK + int(rng.integers(0, CHUNK - 4))
    size, gate = DEPTHS[depth]
    # At 2^127 the write and the unit it multiplies stay below fp32's largest (1.5 times 1.3).
    large, unit = (size * rng.uniform(1, 2), rng.uniform(1, 2)) if gate is None else (
        size * rng.uniform(1, 1.5), rng.uniform(1, 1.3))
    k, v = np.zeros((TOKENS, KEY)), np.zeros((TOKENS, VALUE))
    k[write, 0], v[write, 0] = (large, unit) if side == "keys" else (unit, large)
    g, e = -rng.uniform(0, 1e-2, (TOKENS, KEY)), -rng.uniform(0, 1e-2, (TOKENS, VALUE))
    gated = g if side == "keys" else e
    gated[:] = np.round(gated * 1024) / 1024
    gated[write + 1:write + 4] = -rng.integers(39, 42, (3, gated.shape[1])) if gate is None else gate
    q = rng.standard_normal((TOKENS, KEY))
    q[:(write // CHUNK + 1) * CHUNK] = 0.0
    drawn = (q, k, v, g, e, np.ones(TOKENS), np.zeros((KEY, VALUE)))
    return tuple(jnp.asarray(x, jnp.float32) for x in drawn)


def scalar_gla(h, q, k, v, g, beta):
    """GLA's token under a decay a head's: the state decayed by `exp(g)`, then written."""
    del q
    return jnp.exp(g) * h + beta * k[:, None] * v[None, :]


@pytest.mark.parametrize(("update_fn", "operands"), [(scalar_gla, GATED), (gla, KIMI)],
                         ids=["a decay a head's", "a decay a key's"])
def test_a_nan_key_reads_nan_through_a_decay_that_underflows(update_fn, operands):
    """GLA's dual form (an H100's) over one chunk whose every log decay is -80, so the span from token 0 to
    token 2 underflows to a live zero, and whose first key is NaN: token 2 reads NaN, as the recurrence does
    (its state NaN from token 0 on), the pair kept where only a crossed decay (`scan._crossed`'s negative
    zero) drops one, never one that underflows (row 8808: a pair dropped on any zero read finite)."""
    declared = scan.Scan(update_fn, gated_readout, operands, walked="time", state=((KEY, VALUE), jnp.float32))
    rng = np.random.default_rng(8808)
    keys = rng.standard_normal((CHUNK, KEY))
    keys[0] = np.nan
    values = {"q": jnp.asarray(rng.standard_normal((CHUNK, KEY)), jnp.float32),
              "k": jnp.asarray(keys, jnp.float32),
              "v": jnp.asarray(rng.standard_normal((CHUNK, VALUE)), jnp.float32),
              "g": jnp.full((CHUNK,) + (() if operands is GATED else (KEY,)), -80.0, jnp.float32),
              "beta": jnp.full((CHUNK,), 0.5, jnp.float32)}
    with generation.assumed("sm90"):
        forms = scan.derive_scan(declared, saturation=SATURATION)
        outputs = forms.mapped(forms.prepare(values), forms.init({}))
    assert np.isnan(np.asarray(outputs[2])).all()


APART = dataclasses.replace(TWO_SIDED_FORMS, reads="apart")
"""Two-sided GLA read apart from its own write, which no form takes."""


