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
from reference_error import assert_as_exact, assert_within_roundings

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


def test_a_scaled_reads_forward_over_reverse_scales_its_direction_before_its_products():
    """A scaled read of a state (`contraction.scaled_contract`, `i,ij->j`, its scale 2^-80) differentiated
    forward over reverse: the reader's gradient along the state's direction (2^80, a cotangent of 2^80) is
    the scale times both, 2^80, finite, its products never formed before the scale meets them (2^160 past
    float32's largest): every order above the first the meaning's, the scale and operands unlanded factors
    of one product."""
    from dew.algebra import contraction

    read = contraction.scaled_contract("i,ij->j", np.float32(2.0 ** -80), np.dtype(np.float32))
    reader, state = jnp.ones(1, jnp.float32), jnp.ones((1, 1), jnp.float32)
    cotangent, direction = jnp.full(1, 2.0 ** 80, jnp.float32), jnp.full((1, 1), 2.0 ** 80, jnp.float32)

    def readers_gradient(state):
        return jax.vjp(lambda reader: read(reader, state), reader)[1](cotangent)[0]

    _, tangent = jax.jvp(readers_gradient, (state,), (direction,))
    np.testing.assert_array_equal(np.asarray(tangent), np.full(1, 2.0 ** 80, np.float32))


def test_a_scaled_reads_second_order_keeps_a_reduced_states_placement():
    """A scaled read (`contraction.scaled_contract`, `i,ij->j`) of a state an Explicit mesh holds reduced
    over its axis, the reader replicated, differentiated in the reader and then in the state: its second
    order (the meaning's, its scale and operands one product's unlanded factors) traces to the type the read
    as written does, its einsum's: the product holds no reduced axis, as a dot_general holds none
    (`ratios._ratio_abstract`, where an unpacked spec was refused by the pin and a kept one disagreed)."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    from dew.algebra import contraction

    scale = np.float32(2.0 ** -80)
    read = contraction.scaled_contract("i,ij->j", scale, np.dtype(np.float32))

    def written(reader, state):
        return jnp.einsum("i,ij->j", scale * reader, state)

    def second(function):
        def taken(reader, state, along_reader, along_state):
            def in_reader(state):
                return jax.jvp(lambda moving: function(moving, state), (reader,), (along_reader,))[1]
            return jax.jvp(in_reader, (state,), (along_state,))[1]
        return taken

    mesh = AbstractMesh((2,), ("x",), axis_types=(AxisType.Explicit,))
    with jax.sharding.use_abstract_mesh(mesh):
        reader = jax.ShapeDtypeStruct((4,), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))
        state = jax.ShapeDtypeStruct((4, 8), jnp.float32,
                                     sharding=NamedSharding(mesh, PartitionSpec(reduced={"x"})))
        assert (jax.eval_shape(second(read), reader, state, reader, state)
                == jax.eval_shape(second(written), reader, state, reader, state))


def test_a_scaled_reads_mixed_second_order_meets_its_scale_with_both_directions():
    """A scaled read (`contraction.scaled_contract`, `i,ij->j`, its scale 2^-80) of one entry differentiated
    in its state (a direction of 2^100) and then in its reader (one of 2^-80): its mixed second derivative,
    the scale times both directions, is the finite 2^-60, the scale never met with the reader's direction
    alone (2^-160, past float32's least subnormal: every derivative above the first the ratio's exact one,
    `ratios._realized`)."""
    from dew.algebra import contraction

    read = contraction.scaled_contract("i,ij->j", np.float32(2.0 ** -80), np.dtype(np.float32))
    reader, state = jnp.ones(1, jnp.float32), jnp.ones((1, 1), jnp.float32)

    def in_state(reader):
        along = jnp.full((1, 1), 2.0 ** 100, jnp.float32)
        return jax.jvp(lambda state: read(reader, state), (state,), (along,))[1]

    _, mixed = jax.jvp(in_state, (reader,), (jnp.full(1, 2.0 ** -80, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(mixed), np.full(1, 2.0 ** -60, np.float32))


def test_a_decayed_values_mixed_second_order_meets_its_decay_with_both_directions():
    """`scan.scaled_exp` of a value of one at an exponent of -60 differentiated in its exponent (a direction
    of 2^100) and then in its value (one of 2^-100): its mixed second derivative, the decay times both
    directions, is the normal `e^-60`, the decay never met with the value's direction alone (`2^-100 e^-60`,
    past float32's least subnormal: every derivative above the first the range-exact scaled product's,
    `ratios._decayed`)."""
    value, exponent = jnp.ones(1, jnp.float32), jnp.full(1, -60.0, jnp.float32)

    def in_exponent(value):
        return jax.jvp(lambda exponent: scan.scaled_exp(value, exponent), (exponent,),
                       (jnp.full(1, 2.0 ** 100, jnp.float32),))[1]

    _, mixed = jax.jvp(in_exponent, (value,), (jnp.full(1, 2.0 ** -100, jnp.float32),))
    # The exponential's split factors and the landing: a few roundings of float32's, from float64's `e^-60`.
    assert_within_roundings(np.asarray(mixed), np.full(1, np.exp(-60.0)), roundings=8, dtype=np.float32)


@pytest.mark.parametrize("summed", [False, True], ids=["kept", "summed"])
def test_a_ratios_derivative_along_an_operand_narrower_than_its_domain_holds_its_extent(summed):
    """A ratio `x + y` of IEEE products (`ratios.Ratio`), `x` of one entry and `y` of three, differentiated in
    `x` alone: its tangent `dx` over the three entries `y` gives the domain (its derivative reading `dx`
    alone, `y` kept for the extent), and summed over that axis `dx` once (`Ratio.over`'s account: a term of
    no extent along an axis summed over counted once, as the value it differentiates counts `x`), as the
    windowed engine computes it."""
    from dew.algebra import ratios, windows

    terms = ((1.0, (("v", 0),)), (1.0, (("v", 1),)))
    form = ratios.Ratio(terms, (), 0, reduced=False, units=windows.Units(), over=(0,) if summed else (),
                        ieee_products=True)
    x, y, dx = jnp.ones(1, jnp.float32), jnp.arange(3.0, dtype=jnp.float32), jnp.full(1, 0.5, jnp.float32)
    _, tangent = jax.jvp(lambda x: ratios.ratio([x, y], form), (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(tangent), np.full(1 if summed else 3, 0.5, np.float32))


def test_a_plain_first_derivative_keeps_the_zero_of_a_direction_it_does_not_read():
    """A ratio `x + y` of IEEE products (`ratios.Ratio`), `x` of one entry and `y` of three, differentiated in
    `x` alone along zero (a first derivative a plain evaluation holds, `ratios._plain_tangent`, reading `y`
    for its extent alone), then that tangent's square root differentiated in `y`: no term of the tangent
    reads `y`, so its derivative there is a symbolic zero, which the root's own (`0.5 / 0` at zero) never
    multiplies: zero, never `0 * inf`'s NaN."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0),)), (1.0, (("v", 1),))), (), 0, reduced=False, units=windows.Units(),
                        ieee_products=True)
    x, y = jnp.ones(1, jnp.float32), jnp.arange(3.0, dtype=jnp.float32)

    def rooted(y):
        _, tangent = jax.jvp(lambda x: ratios.ratio([x, y], form), (x,), (jnp.zeros_like(x),))
        return jnp.sqrt(tangent)

    _, along = jax.jvp(rooted, (y,), (jnp.ones_like(y),))
    np.testing.assert_array_equal(np.asarray(along), np.zeros(3, np.float32))


@pytest.mark.parametrize(("coefficient", "scale", "value"), [(2.0**700, 2.0**400, 2.0**-400),
                                                            (2.0**-700, 2.0**-400, 2.0**700)],
                         ids=["past the largest", "beneath the least"])
def test_a_ratios_power_of_two_scale_meets_its_coefficient_in_the_term(coefficient, scale, value):
    """A float64 ratio `c s x` (`ratios.Ratio`), its units' scale `s` a power of two taken into its term's
    coefficient (`windows._Factors.scale_power`) where `c s` alone passes float64's range (overflows, or
    rounds to zero) and the term `c s x` is within it: the term, the scale's power of two summed beside the
    coefficient's exponent, never their product formed apart."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((coefficient, (("s",), ("v", 0))),), (), 0, reduced=False,
                        units=windows.Units(scale=scale))
    with jax.enable_x64(new_val=True):
        made = ratios.ratio([jnp.full(1, value, jnp.float64)], form)
    np.testing.assert_array_equal(np.asarray(made), np.full(1, coefficient * (scale * value), np.float64))


def test_a_contractions_first_derivative_meets_a_coefficient_past_the_format_with_its_products():
    """A float32 contraction `c x y` (`ratios.Ratio`, IEEE products) of `c = 2^130`, past float32's largest,
    and `x = y = 2^-70`, its value `2^-10` and its tangent along `x` (`c y`, `2^60`) within it: the first
    derivative no plain evaluation holds (its coefficient no float32), a ratio's, never the coefficient
    rounded to infinity on the first operand."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((2.0**130, (("v", 0), ("v", 1))),), (), 0, reduced=False, units=windows.Units(),
                        ieee_products=True)
    x = y = jnp.full(2, 2.0**-70, jnp.float32)
    value, tangent = jax.jvp(lambda x: ratios.ratio([x, y], form), (x,), (jnp.ones_like(x),))
    np.testing.assert_array_equal(np.asarray(value), np.full(2, 2.0**-10, np.float32))
    np.testing.assert_array_equal(np.asarray(tangent), np.full(2, 2.0**60, np.float32))


@pytest.mark.parametrize("owe", [0, 100], ids=["unit", "past the format beside its direction"])
def test_an_owed_scales_first_derivatives_round_each_product_once_with_its_power(owe):
    """A float32 scale's site `2^owe x f` (`ratios.Ratio`, owed: `templates.gemm.factored`'s), `f = 2^-149` a
    subnormal scale broadcast along `x`'s two rows of `2^-126`: its tangent along `2^100` and its cotangents
    of `2^100`, each product rounded once with its power owed (`ratios._owed`), are the exact
    `2^(owe - 49)`, `2^(owe - 49)` and the rows' sum `2^(owe - 25)`; the power met with the direction
    first, `2^200`, was infinity where each product is within range (an einsum's coefficient on its first
    operand)."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((2.0**owe, (("v", 0), ("v", 1))),), (), 0, reduced=False, units=windows.Units(),
                        ieee_products=True, owed=True)
    x, scale = jnp.full((2, 3), 2.0**-126, jnp.float32), jnp.full((1, 3), 2.0**-149, jnp.float32)
    along = jnp.full((2, 3), 2.0**100, jnp.float32)
    _, tangent = jax.jvp(lambda x: ratios.ratio([x, scale], form), (x,), (along,))
    _, pull = jax.vjp(lambda x, scale: ratios.ratio([x, scale], form), x, scale)
    to_x, to_scale = pull(along)
    np.testing.assert_array_equal(np.asarray(tangent), np.full((2, 3), 2.0**(owe - 49), np.float32))
    np.testing.assert_array_equal(np.asarray(to_x), np.full((2, 3), 2.0**(owe - 49), np.float32))
    np.testing.assert_array_equal(np.asarray(to_scale), np.full((1, 3), 2.0**(owe - 25), np.float32))


def test_a_plain_first_derivatives_cotangent_is_placed_as_its_operand_on_an_explicit_mesh():
    """Reverse mode through a ratio `x f` of IEEE products (`ratios.Ratio`, its first derivative one einsum)
    on an Explicit two-device mesh, `x` replicated and `f` split over the devices (2 and 3): `x`'s gradient
    is `f`, placed replicated as `x` is (`ratios._plain_tangent`'s pullback), not `f`'s split, which the
    transpose's type check refuses."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0), ("v", 1))),), (), 0, reduced=False, units=windows.Units(),
                        ieee_products=True)
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.ones((2,), jnp.float32), NamedSharding(mesh, PartitionSpec(None)))
        scale = jax.device_put(jnp.asarray([2.0, 3.0], jnp.float32),
                               NamedSharding(mesh, PartitionSpec("data")))
        got = jax.jit(jax.grad(lambda x, scale: jnp.sum(ratios.ratio([x, scale], form))))(x, scale)
    assert got.sharding.spec == PartitionSpec(None), got.sharding
    np.testing.assert_array_equal(np.asarray(got), np.asarray([2.0, 3.0], np.float32))


_M = float(np.finfo(np.float32).max)


@pytest.mark.parametrize(("terms", "owed", "operands", "directions", "expected"), [
    (((1.0, (("v", 0), ("v", 1))),), True, ([0.0], [_M, -_M, 1.0]), ([2.0], None), 2.0),
    (((1.0, (("v", 0),)), (1.0, (("v", 1),))), True, ([0.0], [0.0, 0.0, 0.0]), ([1.0], [1.0, 1.0, 1.0]), 6.0),
    (((1.0, (("v", 0),)),), False, ([0.0], [0.0, 0.0, 0.0]), ([1.0], None), 3.0),
], ids=["owed products summed past the format", "owed terms across a broadcast",
        "an einsum across an axis no term holds"])
def test_a_plain_first_derivatives_sum_across_is_the_ratios(terms, owed, operands, directions, expected):
    """A first derivative summed across an axis (`Ratio.across`: a quotient's sum over the domain, a term
    without the axis counted over its extent there), of float32 operands `x` of one entry and `y` of three:
    the ratio's, landed once (`ratios._ratio_sum`), where a plain evaluation would land each owed product
    before the sum (`M - M + 1` times 2: infinity less infinity) or count a term once (`_owed`'s, an
    einsum's of terms that hold none of the axis): the tangent along the directions given (none, `y`
    still) is `expected`."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(terms, (), 0, reduced=False, units=windows.Units(), across=(0,), ieee_products=True,
                        owed=owed)
    x, y = (jnp.asarray(each, jnp.float32) for each in operands)
    along = [jnp.asarray(each, jnp.float32) if each is not None else jnp.zeros_like(value)
             for each, value in zip(directions, (x, y), strict=True)]
    _, tangent = jax.jvp(lambda x, y: ratios.ratio([x, y], form), (x, y), tuple(along))
    np.testing.assert_array_equal(np.asarray(tangent), np.full(np.shape(tangent), expected, np.float32))


def test_a_decayed_ratios_sum_over_an_axis_cancels_before_it_lands():
    """A decayed ratio `x y exp(e - r)` of no denominator summed across `y`'s axis (`ratios.Ratio`, a
    transpose's sum), `x` of zero and `y` of `[M, -M, 1]` (`M` float32's largest), differentiated in `x`
    along 2: its tangent `2M - 2M + 2` is the 2 its sum lands at, each entry never landed apart before the
    sum (`+inf - inf`, NaN: `ratios._decayed` leaves a summed form to the windowed engine)."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0), ("v", 1), ("e", 2, 3))),), (), 0, reduced=False,
                        units=windows.Units(), across=(0,))
    largest = float(np.finfo(np.float32).max)
    x, y = jnp.zeros(1, jnp.float32), jnp.asarray([largest, -largest, 1.0], jnp.float32)
    zero = jnp.zeros(1, jnp.float32)
    along = jnp.full(1, 2.0, jnp.float32)
    _, tangent = jax.jvp(lambda x: ratios.ratio([x, y, zero, zero], form), (x,), (along,))
    np.testing.assert_array_equal(np.asarray(tangent), np.full(1, 2.0, np.float32))


def test_a_scaled_reads_reader_cotangent_meets_its_scale_with_the_state_first():
    """A scaled read (`contraction.scaled_contract`, `i,ij->j`, its scale 2^80) of a state of 2^-100 pulled
    back along a cotangent of 2^80: its reader's cotangent, the scale times the state times the cotangent, is
    the finite 2^60, the scale met with the state first as the transpose's remaining operand (2^-20), never
    with the cotangent (2^160, infinite: `ratios._cotangent_of` takes the operand's place last)."""
    from dew.algebra import contraction

    read = contraction.scaled_contract("i,ij->j", np.float32(2.0 ** 80), np.dtype(np.float32))
    reader, state = jnp.ones(1, jnp.float32), jnp.full((1, 1), 2.0 ** -100, jnp.float32)
    (pulled,) = jax.vjp(lambda reader: read(reader, state), reader)[1](jnp.full(1, 2.0 ** 80, jnp.float32))
    np.testing.assert_array_equal(np.asarray(pulled), np.full(1, 2.0 ** 60, np.float32))
