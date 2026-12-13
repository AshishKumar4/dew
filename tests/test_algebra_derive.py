"""Compare derived attention walks with the whole operand function and exercise persistent storage."""

import functools
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algebra_support import shaped, walked
from reference_error import assert_as_exact, assert_within_roundings

from dew.algebra import SATURATION, derive, walks
from dew.algebra.forms import Derived
from dew.nn import precision

QUERIES, KEYS, WIDTH, TILE = 16, 96, 32, 32


def attention(q, k, v, rows, keys):
    """Softmax over keys of the scaled logits, then the values: the max-shifted form a model writes."""
    del rows, keys
    s = (q @ k.T) * WIDTH ** -0.5
    m = jnp.max(s, axis=-1)
    p = jnp.exp(s - m[:, None])
    return (p @ v) / jnp.sum(p, axis=-1)[:, None]


AXES = {"q": ("rows", "width"), "k": ("keys", "width"), "v": ("keys", "values"), "rows": ("rows",),
        "keys": ("keys",)}
ROWS, PLACES = jnp.arange(QUERIES) * (KEYS // QUERIES), jnp.arange(KEYS)
"""The queries' places (each query a few keys on from the last) and the keys'."""


def whole(function):
    """`function` on (q, k, v), its places the whole sequence's."""
    return lambda q, k, v: function(q, k, v, ROWS, PLACES)


def draw(seed):
    """Move the largest logit between tiles over six decades of magnitude."""
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(-1, 2, (QUERIES, 1))
    return (jnp.asarray(rng.standard_normal((QUERIES, WIDTH)) * scale, jnp.float32),
            jnp.asarray(rng.standard_normal((KEYS, WIDTH)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEYS, WIDTH)), jnp.float32))


def declared(function, **numerics) -> derive.Reduction:
    return derive.Reduction(function, AXES, walked="keys", **numerics)


def walked_whole(forms: Derived):
    def run(q, k, v):
        values = {"q": q, "k": k, "v": v, "rows": ROWS, "keys": PLACES}
        tiles = [{name: value[start:start + TILE] if AXES[name][0] == "keys" else value
                  for name, value in values.items()} for start in range(0, KEYS, TILE)]
        return forms.finish(walked(forms, tiles), values, shapes=shaped(tiles[0]))

    return run


def held(q, k, v, rows, keys):
    """Attention whose largest logit weighs exactly 1, its exponent held to 0 by a select (the accurate
    form's weights over scaled logits, against a compiler's contraction of the scale into the subtraction)."""
    del rows, keys
    s = (q @ k.T) * WIDTH ** -0.5
    m = jnp.max(s, axis=-1)
    p = jnp.exp(jnp.where(s < m[:, None], s - m[:, None], 0.0))
    return (p @ v) / jnp.sum(p, axis=-1)[:, None]


def held_floored(q, k, v, rows, keys):
    """Causal attention with the maximum floored at the least finite fp32 value."""
    seen = (keys[None, :] <= rows[:, None]) & (rows[:, None] > 0)
    s = jnp.where(seen, (q @ k.T) * WIDTH ** -0.5, -jnp.inf)
    safe = jnp.maximum(jnp.max(s, axis=-1), jnp.finfo(s.dtype).min)[:, None]
    p = jnp.exp(jnp.where(s < safe, s - safe, 0.0))
    return (p @ v) / jnp.where(jnp.sum(p, axis=-1) == 0, 1.0, jnp.sum(p, axis=-1))[:, None]


def raw(q, k, v, rows, keys):
    """Attention over its raw products, the scale taken after the subtraction (the accurate form's raw
    logits: the largest's exponent exactly 0, whatever the scale)."""
    del rows, keys
    s = q @ k.T
    m = jnp.max(s, axis=-1)
    p = jnp.exp((s - m[:, None]) * SCALE)
    return (p @ v) / jnp.sum(p, axis=-1)[:, None]


SCALE = WIDTH ** -0.5


def natural_exp(x, scale=1.0):
    """An exponential of the declaration's own, of `x` times `scale`: `exp` by way of `exp2` (a launch's
    lowering of it)."""
    return jnp.exp2(x * np.float32(scale * np.log2(np.e)))


def compensated_rescale(carried, now, scale=1.0):
    """`exp((carried - now) scale)` with the subtraction's rounding carried to first order (TwoSum), as
    attention's accurate form rescales a state."""
    difference, error = precision.two_sum(carried, -now)
    factor = natural_exp(difference, scale)
    return jnp.where(jnp.isfinite(error), factor * (1.0 + error * scale), factor)


def row_scaled_attention(q, k, v, rows, keys):
    """Softmax of a contraction with a bounded scale along its kept query axis."""
    del keys
    scale = jnp.tanh(rows.astype(q.dtype)) * 0.125
    scores = (jnp.tanh(q) * scale[:, None]) @ jnp.tanh(k).T
    weights = jnp.exp(scores - jnp.max(scores, axis=-1, keepdims=True))
    return (weights @ v) / jnp.sum(weights, axis=-1)[:, None]


def test_the_engine_rewrites_a_derived_walk_and_it_computes_the_declared_function():
    """A linear rewrite inside the derived attention walk fires and
    holds check 1 against the written whole-operand function (docs/design/algebra.md §6.9)."""
    from dew.nn.kernels.templates import report

    derived = walks.derive(declared(row_scaled_attention), accurate=False, saturation=SATURATION)
    q, k, v = draw(0)
    with report.refusals():
        jax.make_jaxpr(walked_whole(derived))(q, k, v)
        fired = [made.fired for made in report.rewrites()]
    assert any(counts.get("linear", 0) > 0 for counts in fired), fired
    assert_as_exact(jax.jit(walked_whole(derived)), jax.jit(whole(row_scaled_attention)), draw,
                    "row-scaled contraction rewritten", seeds=8)


def test_a_lagging_maximums_walk_computes_the_declared_function():
    """A walk whose carried maximum moves only past a lag (`derive.Reduction.lag`, FlashAttention-4's rescale
    threshold) computes the written function (check 1), its largest logit moving between tiles."""
    derived = walks.derive(declared(row_scaled_attention, lag=8.0), accurate=False, saturation=SATURATION)
    assert_as_exact(jax.jit(walked_whole(derived)), jax.jit(whole(row_scaled_attention)), draw,
                    "lagging maximum", seeds=8)


def returned_maximum(logits):
    """A walked maximum returned as it is."""
    return jnp.max(logits, axis=1)


def anchored(logits):
    """The softmax's weights of the logits and their sum, over the logits' maximum."""
    weights = jnp.exp(logits - jnp.max(logits, axis=1)[:, None])
    return weights, jnp.sum(weights, axis=1)


def maximum_beside_its_mean(logits):
    """The softmax's mean of the logits, a quotient its lag leaves exact, beside its anchoring maximum."""
    weights, total = anchored(logits)
    return jnp.sum(weights * logits, axis=1) / total, jnp.max(logits, axis=1)


def guarded_past_two(logits):
    """A walked sum over its guard against a value the anchor's scale moves (`total > 2`)."""
    _, total = anchored(logits)
    return total / jnp.where(total > 2, total, 1.0)


def guard_the_other_way(logits):
    """The softmax's mean over a guard taking its literal where the sum is not zero."""
    weights, total = anchored(logits)
    return jnp.sum(weights * logits, axis=1) / jnp.where(total == 0, total, 1.0)


def two_anchors(logits, others):
    """Two walked sums, each over its own maximum (`S(x) / S(y)`)."""
    return anchored(logits)[1] / anchored(others)[1]


def outer_quotient(logits):
    """A walked sum over itself across its rows (`s[:, None] / s[None, :]`)."""
    _, total = anchored(logits)
    return total[:, None] / total[None, :]


def guarded_contraction(logits, others):
    """A walked sum over a guard of a contraction, which is zero where its values are, not its row empty."""
    weights, total = anchored(logits)
    summed = jnp.sum(weights * others, axis=1)
    return total / jnp.where(summed == 0, 1.0, summed)


def held_mean(logits):
    """The softmax's mean, its largest weight held to 1 by a select (`exp(where(x < m, x - m, 0))`)."""
    peak = jnp.max(logits, axis=1)[:, None]
    weights = jnp.exp(jnp.where(logits < peak, logits - peak, 0.0))
    return jnp.sum(weights * logits, axis=1) / jnp.sum(weights, axis=1)


def narrowed_total(logits):
    """A walked sum over itself cast through float16, which a lagging anchor's scale overflows."""
    _, total = anchored(logits)
    return total / total.astype(jnp.float16).astype(jnp.float32)


def transposed_guard(logits):
    """A walked sum's rows over a guard comparing other rows (`where(A.T == 0, 1, A)`)."""
    _, total = anchored(logits)
    rows = jnp.broadcast_to(total[:, None], (total.shape[0], total.shape[0]))
    return rows / jnp.where(rows.T == 0, 1.0, rows)


def shifted_weights(logits):
    """Weights of the logits shifted past their maximum (`exp((x + 4) - max(x))`), cast through float16."""
    weights = jnp.exp((logits + 4.0) - jnp.max(logits, axis=1)[:, None])
    return jnp.sum(weights.astype(jnp.float16).astype(jnp.float32), axis=1) / jnp.sum(weights, axis=1)


def guarded_mean(logits):
    """The softmax's mean over its empty row's guard (`jnp.where(total == 0, 1, total)`)."""
    weights, total = anchored(logits)
    return jnp.sum(weights * logits, axis=1) / jnp.where(total == 0, 1.0, total)


@pytest.mark.parametrize(("function", "refused"), [
    (returned_maximum, True), (maximum_beside_its_mean, True), (guarded_past_two, True),
    (guard_the_other_way, True), (two_anchors, True), (outer_quotient, True), (guarded_contraction, True),
    (held_mean, True), (narrowed_total, True), (transposed_guard, True), (shifted_weights, True),
    (guarded_mean, False)],
    ids=lambda case: getattr(case, "__name__", str(case)))
def test_a_lagging_walk_reading_a_stale_anchor_is_refused(function, refused):
    """A lag leaves the carried maximum behind the tiles' (`derive.Reduction.lag`): a walk returning it (alone
    or beside a quotient the lag leaves exact), guarding a sum against a value its scale moves, taking the
    guard's literal where the sum is not zero or guarding a contraction (zero where its values are),
    dividing sums of two maxima or of two rows, holding its weights to 1 at the maximum, casting a sum or
    weights past 1 at the maximum through a float a lagged scale overflows, or guarding a sum by another
    layout's comparison is refused, where its forms would read a stale anchor; a quotient over its empty
    row's guard walks to the function's value, its maximum moving within the lag between tiles."""
    names = tuple(inspect.signature(function).parameters)
    declaration = derive.Reduction(function, dict.fromkeys(names, ("rows", "keys")), walked="keys", lag=8.0)
    derived = walks.derive(declaration, accurate=False, saturation=SATURATION)
    logits = np.arange(32, dtype=np.float32).reshape(4, 8) % 7 + np.arange(4, dtype=np.float32)[:, None]
    values = dict.fromkeys(names, logits)
    tiles = [{name: value[:, start:start + 4] for name, value in values.items()} for start in (0, 4)]
    if refused:
        with pytest.raises(derive.Refused):
            derived.init(shaped(tiles[0]))
        return
    finished = derived.finish(walked(derived, tiles), values, shapes=shaped(tiles[0]))
    exact = logits.astype(np.float64)
    weights = np.exp(exact - exact.max(axis=1, keepdims=True))
    assert_within_roundings(np.asarray(finished), (weights * exact).sum(axis=1) / weights.sum(axis=1),
                            roundings=24, dtype=np.float32)


def bfloat16_weighed(logits, values):
    """The softmax-weighted values, the weights reaching their contraction in bfloat16 as the attention
    template's do (`p.astype(values.dtype)`), the maximum floored as it floors it."""
    peak = jnp.maximum(jnp.max(logits, axis=1), jnp.finfo(logits.dtype).min)
    weights = jnp.exp(logits - peak[:, None])
    summed = jnp.dot(weights.astype(values.dtype), values, preferred_element_type=jnp.float32)
    return summed / jnp.sum(weights, axis=1)[:, None]


def test_a_lagging_walk_of_bfloat16_weights_walks_to_its_value():
    """A lagging walk casting its anchored weights to bfloat16 for their contraction (each at most the lag's
    powers of two past 1 where the anchor lags, which bfloat16 holds) walks to its value, its maximum moving
    within the lag between tiles."""
    axes = {"logits": ("rows", "keys"), "values": ("keys", "width")}
    declaration = derive.Reduction(bfloat16_weighed, axes, walked="keys", lag=8.0)
    derived = walks.derive(declaration, accurate=False, saturation=SATURATION)
    logits = np.arange(32, dtype=np.float32).reshape(4, 8) % 7 + np.arange(4, dtype=np.float32)[:, None]
    values = (np.arange(16, dtype=np.float32).reshape(8, 2) / 8).astype(jnp.bfloat16)
    tiles = [{"logits": logits[:, start:start + 4], "values": values[start:start + 4]} for start in (0, 4)]
    finished = derived.finish(walked(derived, tiles), {"logits": logits, "values": values},
                              shapes=shaped(tiles[0]))
    exact = logits.astype(np.float64)
    weights = np.exp(exact - exact.max(axis=1, keepdims=True))
    truth = weights @ values.astype(np.float64) / weights.sum(axis=1, keepdims=True)
    assert_within_roundings(np.asarray(finished, np.float64), truth, roundings=8, dtype=jnp.bfloat16)


@pytest.mark.parametrize("stated", ["held", "held floored", "declared numerics", "raw"])
def test_an_accurate_declarations_own_forms_walk_as_its_function(stated):
    """Accurate declarations (exact unit weights, a floored maximum, scaled raw logits or a custom
    exponential and rescale) walk every key tile on par with the whole-operand function (check 1)."""
    function = {"held": held, "held floored": held_floored, "declared numerics": attention,
                "raw": raw}[stated]
    numerics = {"declared numerics": {"exponential": natural_exp, "rescale": compensated_rescale},
                "raw": {"exponential": natural_exp,
                        "rescale": functools.partial(compensated_rescale, scale=SCALE)}}
    declaration = declared(function, **numerics.get(stated, {}))
    forms = walks.derive(declaration, accurate=True, saturation=SATURATION)
    assert_as_exact(jax.jit(walked_whole(forms)), jax.jit(whole(function)), draw, f"{stated} walked",
                    seeds=16)


def test_a_declarations_own_quotient_divides_its_finish_by_each_rows_total():
    """An explicit quotient divides by each row total before broadcast and matches
    plain declaration's where it divides as IEEE does."""
    seen = []

    def quotient(a, b):
        seen.append(b.shape)
        return a / b

    plain = walks.derive(declared(attention), accurate=False, saturation=SATURATION)
    own = walks.derive(declared(attention, quotient=quotient), accurate=False, saturation=SATURATION)
    q, k, v = draw(0)
    expected, found = (np.asarray(walked_whole(forms)(q, k, v)) for forms in (plain, own))
    assert seen and set(seen) == {(QUERIES, 1)}, seen
    np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize("mode", ["walk", "merge"])
def test_masked_moments_ignore_empty_tiles_and_merge_their_neighbors(mode):
    from dew.algebra import moments

    # Dyadic means and variances. Empty tiles contain only inactive observations.
    rows = jnp.asarray([[1., 3., -9., 11., 5., 7.], [2., 4., 6., 8., 10., 12.]], jnp.float32)
    mask = jnp.asarray([[True, True, False, False, True, True], [False] * 6])
    mean, variance = moments.chunked_moments(rows, mask, tile=2, mode=mode)
    np.testing.assert_array_equal(mean, [4., 0.])
    np.testing.assert_array_equal(variance, [5., 0.])


@pytest.mark.parametrize("mode", ["walk", "merge"])
def test_a_zero_mass_tiles_observations_keep_their_one_sided_weight_derivatives(mode):
    """A tile of no weight adds nothing, and its finite observations keep the weight derivatives the written
    law gives them at every order: `x = [2, 2, 3, 3]` under `w = [1, 0, v, 0]` in tiles of two has the
    variance `v / (1 + v)^2`, its derivatives at `v = 0` one and minus four."""
    from dew.algebra import moments

    x = jnp.asarray([[2., 2., 3., 3.]], jnp.float32)
    w = jnp.asarray([[1., 0., 0., 0.]], jnp.float32)

    def variance(w):
        return moments.chunked_moments(x, w, tile=2, mode=mode)[1].sum()

    np.testing.assert_array_equal(np.asarray(jax.grad(variance)(w)), [[0., 0., 1., 1.]])
    second = jax.grad(jax.grad(lambda v: variance(w.at[0, 2].set(v))))(jnp.float32(0))
    assert_within_roundings(np.asarray(second), np.asarray(-4.0), roundings=8, dtype=np.float32)


@pytest.mark.parametrize("mode", ["walk", "merge"])
def test_a_masked_nan_reaches_no_moments_gradient(mode):
    """A NaN under a false mask reaches no gradient of the masked moments: each live observation's is the
    written law's, the masked one's zero."""
    from dew.algebra import moments

    rows = jnp.asarray([[1., np.nan, 3., 5., 7., np.nan]], jnp.float32)
    mask = jnp.asarray([[True, False, True, True, True, False]])

    def total(walk):
        return lambda rows: sum(jnp.sum(each) for each in walk(rows))

    found = jax.grad(total(lambda r: moments.chunked_moments(r, mask, tile=2, mode=mode)))(rows)
    expected = jax.grad(total(lambda r: moments.masked_moments(r, mask)))(rows)
    assert_within_roundings(np.asarray(found), np.asarray(expected), roundings=8, dtype=np.float32)


def test_a_walk_reducing_different_ranks_along_the_same_axis():
    """The time axis survives the feature reduction on the higher-rank input."""
    def project(x, y):
        return jnp.sum(x, axis=0), jnp.sum(y, axis=0)

    axes = {"x": ("time", "features"), "y": ("heads", "features", "time")}
    declaration = derive.Reduction(project, axes, walked="time")
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)
    x = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)
    y = jnp.arange(30, dtype=jnp.float32).reshape(2, 3, 5)
    tiles = [{"x": x[i:i + 1], "y": y[..., i:i + 1]} for i in range(len(x))]
    total, _ = forms.finish(walked(forms, tiles), shapes=shaped(tiles[0]))
    mapped = jnp.concatenate([forms.mapped(tile)[1] for tile in tiles], axis=-1)
    for actual, expected in zip((total, mapped), project(x, y), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_a_quotient_divides_at_the_divisions_own_shape():
    """A quotient under a numerator of no row axis divides at the division's own shape, bit for bit."""
    from jax.extend import core as jcore

    from dew.algebra import terms

    def reciprocal(total):
        return 1.0 / jnp.broadcast_to(total[:, None], (4, 3))

    total = jnp.asarray([1.0, 2.0, 3.0, 4.0], jnp.float32)
    closed = jax.make_jaxpr(reciprocal)(total)
    numerator = closed.jaxpr.eqns[-1].invars[0]
    assert isinstance(numerator, jcore.Literal) and np.shape(numerator.val) == (), closed
    region, seen = terms.region(closed, {}), []
    found = walks.evaluator(region, [*closed.consts, total], {},
                            quotient=lambda a, b: seen.append(b.shape) or a / b)(region.outputs[0])
    assert seen == [(4, 1)], seen
    np.testing.assert_array_equal(np.asarray(found), np.asarray(reciprocal(total)))


def test_a_derivation_stored_in_a_shared_directory_is_read_under_another_cache(tmp_path, monkeypatch):
    """A shared walk survives cache changes and torn writes. Checked and exact walks also key their
    entries by the solver's options, including a walk already held in memory."""
    import dataclasses

    from dew._cache import ALGEBRA
    from dew.nn.kernels.templates import report

    def summed(values):
        return jnp.sum(jnp.exp(values), axis=0)

    declaration = derive.Reduction(summed, {"values": ("keys", "width")}, walked="keys")
    limited = (*ALGEBRA.value.oracle, ("time_limit", 1e6))

    def step(store, cache, seed, *, checked=False, oracle=ALGEBRA.value.oracle, exact=None):
        monkeypatch.setenv("DEW_DERIVED_DIR", str(tmp_path / store))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / cache))
        tile = {"values": jnp.asarray(np.random.default_rng(seed).standard_normal((4, 3)), jnp.float32)}
        with ALGEBRA(dataclasses.replace(ALGEBRA.value, checked=checked, oracle=oracle)):
            forms = exact or walks.derive(declaration, accurate=False, saturation=SATURATION)
            before = dict(report.stored())
            state = forms.step(forms.init(shaped(tile)), tile)
            after = report.stored()
        events = {key for key in after if after[key] > before.get(key, 0)}
        return state, events

    def same(first, other):
        for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(other), strict=True):
            np.testing.assert_array_equal(a, b)

    first, wrote = step("shared", "first", 5)
    entries = sorted((tmp_path / "shared").glob("*.json"))
    second, read = step("shared", "second", 5)
    assert "miss" in wrote and entries and "hit" in read and "miss" not in read
    assert not (tmp_path / "second" / "dew" / "algebra" / "derived").exists()
    same(first, second)
    for entry in entries:
        data = entry.read_bytes()
        entry.write_bytes(data[:len(data) // 2])
    repaired, torn = step("shared", "third", 5)
    assert "miss" in torn and "hit" not in torn
    same(first, repaired)
    assert "hit" in step("shared", "fourth", 5)[1]

    held, wrote = step("held", "first", 6, checked=True)
    restored, read = step("held", "second", 6, checked=True)
    assert "miss" in wrote and "hit" in read and "miss" not in read
    same(held, restored)
    assert "miss" in step("unchecked", "third", 6)[1]
    exact = walks.derive(dataclasses.replace(declaration, exact=True), accurate=False, saturation=SATURATION)
    assert "miss" in step("exact", "first", 7, exact=exact)[1]
    for _, events in (step("unchecked", "fourth", 6, checked=True),
                      step("held", "fifth", 6, checked=True, oracle=limited),
                      step("exact", "second", 7, exact=exact, oracle=limited)):
        assert "miss" in events and "hit" not in events, events

    # Four extents below the only summed extent leave no canonical sizes for this tile.
    deep = derive.Reduction(lambda values: jnp.sum(jnp.exp(values), axis=-1),
                            {"values": ("a", "b", "c", "d", "keys")}, walked="keys")
    tile = {"values": jnp.asarray(np.random.default_rng(7).standard_normal((2, 3, 4, 5, 8)), jnp.float32)}
    forms = walks.derive(deep, accurate=False, saturation=SATURATION)
    state = forms.step(forms.init(shaped(tile)), tile)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(state)), state
