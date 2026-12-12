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
from contract_support import normal_draw
from reference_error import assert_as_exact, assert_within_roundings

from dew.algebra import SATURATION, scan
from dew.nn.kernels import generation
from dew.nn.precision import float32_einsum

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


@pytest.mark.parametrize("placed", ["reduced state", "split apart"])
def test_a_scaled_reads_second_order_keeps_a_reduced_states_placement(placed):
    """A scaled read's second order on an Explicit mesh traces to its einsum's types."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    from dew.algebra import contraction

    scale = np.float32(2.0 ** -80)
    subscripts, shapes, specs = {
        "reduced state": ("i,ij->j", ((4,), (4, 8)), (PartitionSpec(), PartitionSpec(reduced={"x"}))),
        "split apart": ("btk,bpk->btp", ((2, 4, 8), (2, 6, 8)),
                        (PartitionSpec(None, None, "x"), PartitionSpec(None, "x", None)))}[placed]
    read = contraction.scaled_contract(subscripts, scale, np.dtype(np.float32))

    def written(reader, state):
        return jnp.einsum(subscripts, scale * reader, state)

    def second(function):
        def taken(reader, state, along_reader, along_state):
            return jax.jvp(lambda state: jax.jvp(lambda moving: function(moving, state), (reader,),
                                                 (along_reader,))[1], (state,), (along_state,))[1]
        return taken

    mesh = AbstractMesh((2,), ("x",), axis_types=(AxisType.Explicit,))
    with jax.sharding.use_abstract_mesh(mesh):
        reader, state = (jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, spec))
                         for shape, spec in zip(shapes, specs, strict=True))
        assert (jax.eval_shape(second(read), reader, state, reader, state)
                == jax.eval_shape(second(written), reader, state, reader, state))


@pytest.mark.parametrize("wide", [False, True], ids=["default", "x64"])
def test_a_replayed_reads_mixed_derivative_keeps_cancellation_and_ieee_products(wide):
    """The bilinear read's mixed derivative is the same contraction of its two directions."""
    from dew.algebra import contraction

    read = contraction.scaled_contract("i,ij->j", np.float32(0.5), np.dtype(np.float32))

    @jax.jit
    def mixed(dq, dh):
        def first(q):
            return jax.jvp(lambda h: read(q, h), (jnp.zeros_like(dh),), (dh,))[1]
        return jax.jvp(first, (jnp.zeros_like(dq),), (dq,))[1]

    # Opposite products beyond binary32 cancel. The remaining term needs the
    # subnormal reader bit. A nonfinite product in a different column stays local.
    with jax.enable_x64(new_val=wide):
        q = jnp.asarray([2.0 ** 75, 2.0 ** -130, -2.0 ** 75, 0], jnp.float32)
        h = jnp.asarray([[2.0 ** 70, 0, 0], [2.0 ** 80, np.inf, 0],
                         [2.0 ** 70, 0, 0], [0, 0, np.inf]], jnp.float32)
        found = mixed(q, h)
    np.testing.assert_array_equal(found, np.asarray([2.0 ** -51, np.inf, np.nan], np.float32))


def test_a_scaled_reads_mixed_second_order_meets_its_scale_with_both_directions():
    """The read's mixed derivative keeps the scale across the two directions."""
    from dew.algebra import contraction

    read = contraction.scaled_contract("i,ij->j", np.float32(2.0 ** -80), np.dtype(np.float32))
    reader, state = jnp.ones(1, jnp.float32), jnp.ones((1, 1), jnp.float32)

    def in_state(reader):
        along = jnp.full((1, 1), 2.0 ** 100, jnp.float32)
        return jax.jvp(lambda state: read(reader, state), (state,), (along,))[1]

    _, mixed = jax.jvp(in_state, (reader,), (jnp.full(1, 2.0 ** -80, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(mixed), np.full(1, 2.0 ** -60, np.float32))
    def contracted(q, k, scale=32 ** -0.5):
        return contraction.contracted_ratio(("bqd", "bkd"), "bqk", (q, k), scale, jnp.float32,
                                            einsum={"precision": None, "preferred_element_type": jnp.float32})

    def plain(q, k):
        return float32_einsum("bqd,bkd->bqk", q, k, preferred_element_type=jnp.float32) * 32 ** -0.5

    (q, k), (dq, dk), (tq, tk) = (normal_draw([14102, n], (1, 8, 32), (1, 8, 32)) for n in range(3))
    (cotangent,) = normal_draw([14102, 3], (1, 8, 8))

    def orders(function):
        def tangent(x, y):
            return jax.jvp(function, (x, y), (dq, dk))[1]

        def pulled(of):
            return jax.grad(lambda x, y: jnp.sum(of(x, y) * cotangent), argnums=(0, 1))(q, k)

        return jax.jit(lambda: (jax.jvp(tangent, (q, k), (tq, tk))[1], *pulled(function), *pulled(tangent)))()

    for mine, theirs in zip(orders(contracted), orders(plain), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    unit = jnp.zeros((1, 1, 16), jnp.float32).at[..., 0].set(1.0)
    extreme = jax.jvp(lambda x: jax.jvp(lambda y: contracted(x, y, 0.25), (unit,), (-4 * unit,))[1],
                      (2.0 ** 125 * unit,), (2.0 ** 127 * unit,))[1]
    np.testing.assert_array_equal(np.asarray(extreme), np.full((1, 1, 1), -2.0 ** 127, np.float32))


def test_a_decayed_values_mixed_second_order_meets_its_decay_with_both_directions():
    """`scan.scaled_exp`'s mixed second derivative at an exponent of -60 is the normal `e^-60`."""
    value, exponent = jnp.ones(1, jnp.float32), jnp.full(1, -60.0, jnp.float32)

    def in_exponent(value):
        return jax.jvp(lambda exponent: scan.scaled_exp(value, exponent), (exponent,),
                       (jnp.full(1, 2.0 ** 100, jnp.float32),))[1]

    _, mixed = jax.jvp(in_exponent, (value,), (jnp.full(1, 2.0 ** -100, jnp.float32),))
    # The exponential's split factors and the landing: a few roundings of float32's, from float64's `e^-60`.
    assert_within_roundings(np.asarray(mixed), np.full(1, np.exp(-60.0)), roundings=8, dtype=np.float32)


_SUM = ((1.0, (("v", 0),)), (1.0, (("v", 1),)))


@pytest.mark.parametrize(("terms", "settings", "operands", "directions", "tangent", "pulled"), [
    (_SUM, {}, ([1.0], np.arange(3.0)), ([0.5], None), 0.5, None),
    (_SUM, {"over": (0,)}, ([1.0], np.arange(3.0)), ([0.5], None), 0.5, None),
    (_SUM, {"owed": True, "across": (0,)}, ([0.0], np.zeros(3)), ([1.0], np.ones(3)), 6.0, None),
], ids=["kept", "summed", "owed terms across a broadcast"])
def test_a_ratios_derivative_along_an_operand_narrower_than_its_domain_holds_its_extent(
        terms, settings, operands, directions, tangent, pulled):
    """A ratio's tangent and cotangents along a narrower operand hold its extent, summed once."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(terms, (), 0, reduced=False, units=windows.Units(), ieee_products=True, **settings)
    x, y = (jnp.asarray(each, jnp.float32) for each in operands)
    along = tuple(jnp.zeros_like(value) if each is None else jnp.asarray(each, jnp.float32)
                  for each, value in zip(directions, (x, y), strict=True))

    def ratio(x, y):
        return ratios.ratio([x, y], form)

    _, made = jax.jvp(ratio, (x, y), along)
    np.testing.assert_array_equal(np.asarray(made), np.full(made.shape, tangent, np.float32))
    for got, expected in zip(jax.vjp(ratio, x, y)[1](along[0]) if pulled else (), pulled or (), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.full(got.shape, expected, np.float32))


def test_a_reduced_ratios_second_order_counts_each_term_over_the_operands_whole_across():
    """A reduced ratio's second order summed across an axis one of its terms spans alone counts that term over
    the operands' whole there, as its value does: `x z + y w` (`x`, `z` of one column, `y`, `w` of three)
    along `x, y` and then `z, w`, each term one over two states and three columns, twelve."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0), ("v", 1))), (1.0, (("v", 2), ("v", 3)))), (), 0, reduced=True,
                        units=windows.Units(), across=(1,), ieee_products=True)
    narrow, wide = jnp.ones((2, 1), jnp.float32), jnp.ones((2, 3), jnp.float32)

    def along_values(z, w):
        return jax.jvp(lambda x, y: ratios.ratio([x, z, y, w], form), (narrow, wide), (narrow, wide))[1]

    _, mixed = jax.jvp(along_values, (narrow, wide), (narrow, wide))
    np.testing.assert_array_equal(np.asarray(mixed), np.full(mixed.shape, 12.0, np.float32))


def test_a_plain_first_derivative_keeps_the_zero_of_a_direction_it_does_not_read():
    """A derivative independent of a direction has a zero tangent even through a root."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0),)), (1.0, (("v", 1),))), (), 0, reduced=False, units=windows.Units(),
                        ieee_products=True)
    x, y = jnp.ones(1, jnp.float32), jnp.arange(3.0, dtype=jnp.float32)

    def rooted(y):
        _, tangent = jax.jvp(lambda x: ratios.ratio([x, y], form), (x,), (jnp.zeros_like(x),))
        return jnp.sqrt(tangent)

    _, along = jax.jvp(rooted, (y,), (jnp.ones_like(y),))
    np.testing.assert_array_equal(np.asarray(along), np.zeros(3, np.float32))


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

    assert_as_exact(paired(lambda g: scan._decays_of(g, base2=False).between), paired(_plain_between), draw,
                    "the decays' tangent paired", seeds=8)
