"""A recurrence's chunk forms derived from its token update (`dew.algebra.scan`, docs/design/algebra.md §6.9):
the gated delta rule (a decayed, corrected state: the compact WY form) and Kimi's delta attention (its decay
each key's own), each stated token by token, walked in chunks through its derived step and outputs (and two
walks merged), each held to the float64 truth (check 1) against the token-by-token scan; and GLA's dual
form, a NaN key read as NaN through a decay that underflows, as its recurrence reads it."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.algebra import SATURATION, scan
from dew.nn.kernels import generation

TOKENS, CHUNK = 128, 32


def chunk_of(values: dict, index: int, axes: dict, chunk: int = CHUNK) -> dict:
    tokens = slice(index * chunk, (index + 1) * chunk)
    return {name: value[tokens] if axes[name][:1] == ("time",) else value
            for name, value in values.items()}


def stacked_chunks(chunked, values, chunks):
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *(chunked(values, index) for index in chunks))


def walk(forms, values, chunks: range, state, axes: dict, size: int = CHUNK):
    transition = isinstance(state, scan.Walk) and state.transfer is not None
    stacked = stacked_chunks(functools.partial(chunk_of, axes=axes, chunk=size), values, chunks)

    def one(state, chunk):
        prepared = forms.prepare(chunk, transition=transition)
        return forms.step(state, prepared)[0], forms.mapped(prepared, state)

    state, outputs = jax.lax.scan(one, state, stacked)
    return outputs, state


def gated_delta(h, q, k, v, g, beta, exponential=jnp.exp):
    """The gated delta rule `h = exp(g) (h - beta k (k^T h)) + beta k v^T`, its decay `exponential(g)`."""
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
    """A gated rule token by token: outputs and final state, each token reading the state after its update or,
    `reads` "apart", after its decay before its own write."""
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
    """Merging two walks by the second transfer holds check 1 against the token scan."""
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
    """The gated delta rule's and `delta_before`'s chunks, extracted for an A10 and an H100, hold check 1
    against the token scan, outputs and final state."""
    with generation.assumed(target):
        forms = scan.derive_scan(scan.Scan(update_fn, gated_readout, operands, walked="time",
                                           state=((KEY, VALUE), jnp.float32)), saturation=SATURATION)
        assert_as_exact(jax.jit(gated_walk(forms, operands)), jax.jit(gated_tokenwise(update_fn)), draw_fn,
                        f"{update_fn.__name__} on {target}", seeds=8)


def gla(h, q, k, v, g, beta):
    """GLA's token: the state decayed along its keys alone, then written."""
    del q
    return jnp.exp(g)[:, None] * h + beta * k[:, None] * v[None, :]


def scalar_gla(h, q, k, v, g, beta):
    """GLA's token under a decay a head's: the state decayed by `exp(g)`, then written."""
    del q
    return jnp.exp(g) * h + beta * k[:, None] * v[None, :]


@pytest.mark.parametrize(("update_fn", "operands"), [(scalar_gla, GATED), (gla, KIMI)],
                         ids=["a decay a head's", "a decay a key's"])
def test_a_nan_key_reads_nan_through_a_decay_that_underflows(update_fn, operands):
    """The dual GLA form propagates a NaN key across an underflowed decay (row 8808)."""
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


def _plain_between(g):
    """A chunk's decays between positions with no compensation, every pair above the diagonal zero."""
    below = jnp.asarray(np.tril(np.ones((g.shape[0],) * 2, bool)))[..., None]
    prefix = jnp.cumsum(g, axis=0)
    return jnp.where(below, jnp.exp(jnp.where(below, prefix[:, None] - prefix[None, :], 0.0)), 0.0)


def test_the_decay_takes_the_same_tangent_forward_as_backward():
    """A chunk's decays take forward and reverse derivatives on par with JAX's of the plain decays (check 1),
    each batch row's and key's pairing its own (row 5858)."""
    rows, tokens, keys = 4, 64, 16

    def draw(seed):
        rng = np.random.default_rng([0x7A9E, seed])
        return tuple(jnp.asarray(x, jnp.float32) for x in (
            rng.uniform(-3, -1, (rows, tokens, keys)), rng.standard_normal((rows, tokens, keys)),
            rng.standard_normal((rows, tokens, tokens, keys))))

    def paired(decays):
        decays = jax.vmap(decays)

        def run(g, tangent, cotangent):
            forward = jnp.sum(jax.jvp(decays, (g,), (tangent,))[1] * cotangent, axis=(1, 2))
            backward = jnp.sum(tangent * jax.vjp(decays, g)[1](cotangent)[0], axis=1)
            return {"forward": forward, "backward": backward}
        return run

    assert_as_exact(paired(lambda g: scan._decays_value(g, base2=False).between), paired(_plain_between),
                    draw, "the decays' tangent paired", seeds=8)


@pytest.mark.parametrize("restarted", [False, True])
def test_a_chunked_compensated_prefix_of_rows_an_explicit_axis_splits_stays_split(restarted):
    """A chunked compensated prefix (`scan.compensated(chunk=...)`, Mamba-3's turned frames) along a sequence
    whose rows an Explicit mesh axis splits, as a gathered loop's region splits a batch over fsdp, its
    documents' starts given whole where given (as the frames pass them), traces and makes its sums split as
    its values are: its walks carry sums typed as the values they sum, and select between them by flags
    placed as they are."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    mesh = AbstractMesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,))
    split = NamedSharding(mesh, PartitionSpec("fsdp"))
    values = jax.ShapeDtypeStruct((4, 16, 8), jnp.float32, sharding=split)
    whole = NamedSharding(mesh, PartitionSpec())
    restarts = jax.ShapeDtypeStruct((4, 16, 1), jnp.bool_, sharding=whole) if restarted else None

    def prefixes(values, restarts):
        return scan.compensated(values, axis=1, restarts=restarts, chunk=4)

    with jax.sharding.use_abstract_mesh(mesh):
        high, low = jax.eval_shape(prefixes, values, restarts)
    assert high.sharding.spec == low.sharding.spec == PartitionSpec("fsdp", None, None), (high, low)
