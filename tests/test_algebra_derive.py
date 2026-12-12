"""Template forms derived from a declaration (`dew.algebra.derive`, docs/design/algebra.md §6.9): attention's
softmax over keys stated on whole operands, walked in key tiles through its derived step, the walk split in
two and merged, each held to the float64 truth (check 1) against the whole-operand function; and the
declarations no monoid along the walk holds, refused."""

import functools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algebra_support import shaped, walked
from reference_error import assert_as_exact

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


def causal(q, k, v, rows, keys):
    """The same over each query's keys up to its own place (`rows`, `keys`: the queries' and keys'
    places, operands along their axes, so a tile's keys carry their own), the rest masked out by a
    selection."""
    s = (q @ k.T) * WIDTH ** -0.5
    seen = keys[None, :] <= rows[:, None]
    s = jnp.where(seen, s, -jnp.inf)
    m = jnp.max(s, axis=-1)
    p = jnp.where(seen, jnp.exp(s - m[:, None]), 0.0)
    return (p @ v) / jnp.sum(p, axis=-1)[:, None]


def base2(q, k, v, rows, keys):
    """The base-2 form, `log2(e)` folded into the logits' scale."""
    del rows, keys
    s = (q @ k.T) * (WIDTH ** -0.5 * float(np.log2(np.e)))
    m = jnp.max(s, axis=-1)
    p = jnp.exp2(s - m[:, None])
    return (p @ v) / jnp.sum(p, axis=-1)[:, None]


def shifted(q, k, v, rows, keys):
    """Causal attention whose first query sees no key, its maximum shifted safely (`where(m == -inf, 0, m)`)
    and its total guarded: a row of no key gives zeros."""
    s = (q @ k.T) * WIDTH ** -0.5
    seen = (keys[None, :] <= rows[:, None]) & (rows[:, None] > 0)
    s = jnp.where(seen, s, -jnp.inf)
    m = jnp.max(s, axis=-1)
    p = jnp.exp(s - jnp.where(jnp.isneginf(m), 0.0, m)[:, None])
    total = jnp.sum(p, axis=-1)
    return (p @ v) / jnp.where(total == 0, 1.0, total)[:, None]


def products(q, k, v, rows, keys):
    """Causal attention whose products are Dew's (`float32_einsum`, `float32_matmul`): under the suite's wide
    CPU arithmetic each a choice by the platform it lowers for, which the derivation reads as one product."""
    s = precision.float32_einsum("rw,kw->rk", q, k) * WIDTH ** -0.5
    seen = keys[None, :] <= rows[:, None]
    s = jnp.where(seen, s, -jnp.inf)
    m = jnp.max(s, axis=-1)
    p = jnp.where(seen, jnp.exp(s - m[:, None]), 0.0)
    return precision.float32_matmul(p, v) / jnp.sum(p, axis=-1)[:, None]


def softmax_beside_a_half_maximum(q, k, v, rows, keys):
    """A softmax walk beside an unwalked maximum of the queries in fp16, independent of it: each maximum
    takes its own dtype's least value, where one for the whole program refused it (row 3637)."""
    del rows, keys
    s = (q @ k.T) * WIDTH ** -0.5
    p = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
    return (p @ v) / jnp.sum(p, axis=-1)[:, None] + jnp.max(q.astype(jnp.float16), axis=-1).astype(
        jnp.float32)[:, None]


DECLARED: dict[str, tuple[Callable, Literal[2, "e"]]] = {
    "attention": (attention, "e"), "causal": (causal, "e"), "base2": (base2, 2), "shifted": (shifted, "e"),
    "products": (products, "e"), "a softmax beside an fp16 maximum": (softmax_beside_a_half_maximum, "e")}
AXES = {"q": ("rows", "width"), "k": ("keys", "width"), "v": ("keys", "values"), "rows": ("rows",),
        "keys": ("keys",)}
ROWS, PLACES = jnp.arange(QUERIES) * (KEYS // QUERIES), jnp.arange(KEYS)
"""The queries' places (each query a few keys on from the last) and the keys'."""


def whole(function):
    """`function` on (q, k, v), its places the whole sequence's."""
    return lambda q, k, v: function(q, k, v, ROWS, PLACES)


def drawn(rows: int, keys: int):
    """Queries, keys and values at `rows` queries and `keys` keys whose logits span six decades of magnitude
    across rows, so a row's maximum moves from tile to tile and the rescale matters: a function of a
    seed."""
    def made(seed):
        rng = np.random.default_rng(seed)
        scale = 10.0 ** rng.uniform(-1, 2, (rows, 1))
        return (jnp.asarray(rng.standard_normal((rows, WIDTH)) * scale, jnp.float32),
                jnp.asarray(rng.standard_normal((keys, WIDTH)), jnp.float32),
                jnp.asarray(rng.standard_normal((keys, WIDTH)), jnp.float32))

    return made


def draw(seed):
    """`drawn`'s at the tests' queries and keys."""
    return drawn(QUERIES, KEYS)(seed)


def declared(function, exponent: Literal[2, "e"] = "e") -> derive.Reduction:
    """`function`'s walk over the keys."""
    return derive.Reduction(function, AXES, walked="keys", exponent=exponent)


def operands(q, k, v) -> dict:
    return {"q": q, "k": k, "v": v, "rows": ROWS, "keys": PLACES}


def tile_of(values: dict, tile: int) -> dict:
    """Each operand's keys of key tile `tile` (the whole of an operand with no keys axis)."""
    keys = slice(tile * TILE, (tile + 1) * TILE)
    return {name: value[keys] if AXES[name][0] == "keys" else value for name, value in values.items()}


def stepping(kind: type, own):
    """A mainloop's own step (`Derived.step`'s `stepped`) taking each state whose parts are of `kind` by
    `own(state, part)`, every other the forms'."""
    def stepped(states, parts, _advanced):
        return tuple(own(state, part) if isinstance(part, kind) else None
                     for state, part in zip(states, parts, strict=True))

    return stepped


def walked_whole(forms: Derived, stepped=None):
    """The declaration's derived step over every key tile in order (each step's sums `stepped`'s where
    given), finished: a function of (q, k, v)."""
    def run(q, k, v):
        values = operands(q, k, v)
        tiles = [tile_of(values, tile) for tile in range(KEYS // TILE)]
        return forms.finish(walked(forms, tiles, stepped=stepped), values, shapes=shaped(tiles[0]))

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
    """The held form over each query's keys up to its own place, the first query seeing none, its maximum
    floored at fp32's least finite value (`attention_algebra.softmax_of`'s), so that query weighs every key
    0."""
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


def placed(q, k, v, rows, keys):
    """Attention whose logits are placed on a one-device mesh mid-walk (`with_sharding_constraint`), as a
    declaration traced under a mesh places them."""
    del rows, keys
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    s = jax.lax.with_sharding_constraint((q @ k.T) * WIDTH ** -0.5,
                                         jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
    m = jnp.max(s, axis=-1)
    p = jnp.exp(s - m[:, None])
    return (p @ v) / jnp.sum(p, axis=-1)[:, None]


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
    """The derivation joined to the engine (docs/design/algebra.md §6.9): attention's walk derived in one
    e-graph with the engine's rule sets, a bounded row-scaled contraction admitting a linear rewrite inside
    the softmax walk, and the derived walk on par with the written whole-operand function against float64
    (check 1)."""
    from dew.nn.kernels.templates import report

    derived = walks.derive(declared(row_scaled_attention), accurate=False, saturation=SATURATION)
    q, k, v = draw(0)
    with report.refusals():
        jax.make_jaxpr(walked_whole(derived))(q, k, v)
        fired = [made.fired for made in report.rewrites()]
    assert any(counts.get("linear", 0) > 0 for counts in fired), fired
    assert_as_exact(jax.jit(walked_whole(derived)), jax.jit(whole(row_scaled_attention)), draw,
                    "row-scaled contraction rewritten", seeds=8)


@pytest.mark.parametrize("stated", ["held", "held floored", "declared numerics", "raw"])
def test_an_accurate_declarations_own_forms_walk_as_its_function(stated):
    """A declaration under the accurate numerics whose weights hold the largest to 1 by a select (against its
    maximum, or that maximum floored where a query may see no key), or over raw products scaled after their
    subtraction, its exponential carrying the scale, or which
    states its own exponential and rescale (`Reduction.exponential`, `rescale`: attention's accurate
    forward's), walked over every key tile by its derived step and finished: on par with the whole-operand
    function against the float64 truth (check 1)."""
    function = {"held": held, "held floored": held_floored, "declared numerics": attention,
                "raw": raw}[stated]
    numerics = {"declared numerics": {"exponential": natural_exp, "rescale": compensated_rescale},
                "raw": {"exponential": natural_exp,
                        "rescale": functools.partial(compensated_rescale, scale=SCALE)}}
    declaration = derive.Reduction(function, AXES, walked="keys", exponent="e", **numerics.get(stated, {}))
    forms = walks.derive(declaration, accurate=True, saturation=SATURATION)
    assert_as_exact(jax.jit(walked_whole(forms)), jax.jit(whole(function)), draw, f"{stated} walked",
                    seeds=16)


def test_a_declarations_own_quotient_divides_its_finish_by_each_rows_total():
    """A declaration stating its own division (`Reduction.quotient`: attention's finish, a kernel's reciprocal
    of a row and a corrected product): its walk's finish divides by it, each denominator a row's total before
    its broadcast (one along the values' width, so the function divides a row once), and with a quotient
    that divides as IEEE division does it finishes bit for bit as the plain declaration does."""
    seen = []

    def quotient(a, b):
        seen.append(b.shape)
        return a / b

    plain = walks.derive(declared(attention), accurate=False, saturation=SATURATION)
    own = walks.derive(derive.Reduction(attention, AXES, walked="keys", exponent="e", quotient=quotient),
                       accurate=False, saturation=SATURATION)
    q, k, v = draw(0)
    expected, found = (np.asarray(walked_whole(forms)(q, k, v)) for forms in (plain, own))
    assert seen and set(seen) == {(QUERIES, 1)}, seen
    np.testing.assert_array_equal(found, expected)


def test_a_quotient_divides_at_the_divisions_own_shape():
    """A declaration's quotient (`Reduction.quotient`) given a row's total before its broadcast, under a
    numerator of no row axis (a literal one over the total broadcast over a width): its quotient is the
    division's own shape, the plain division's bit for bit."""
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


def latest(q, k, v, rows, keys):
    """Each query's latest key it sees, by place (int32), -1 for a query that sees none."""
    del q, k, v
    seen = (keys[None, :] <= rows[:, None]) & (rows[:, None] > 0)
    return jnp.max(jnp.where(seen, keys[None, :], -1), axis=-1)


def floored(q, k, v, rows, keys):
    """Softmax totals shifted by each query's largest logit or its floor, whichever is larger (`floor`, an
    operand of the queries)."""
    del v, keys
    s = (q @ k.T) * WIDTH ** -0.5
    floor = -jnp.abs(rows.astype(jnp.float32))
    return jnp.sum(jnp.exp(s - jnp.maximum(jnp.max(s, axis=-1), floor)[:, None]), axis=-1)


def weights(q, k, v, rows, keys):
    del rows, keys
    s = q @ k.T
    return jnp.exp(s - jnp.max(s, axis=-1)[:, None])


def backward(q, k, v, do, lse, delta):
    """Attention's gradients from its residuals (each query's log-sum-exp and its `delta`, rowsum(dO * O)):
    the weights recomputed, dV and dK summed over the queries, dQ each query's own."""
    s = (q @ k.T) * WIDTH ** -0.5
    p = jnp.exp(s - lse[:, None])
    dv = p.T @ do
    ds = p * (do @ v.T - delta[:, None])
    return ds @ k * WIDTH ** -0.5, ds.T @ q * WIDTH ** -0.5, dv


def gradients(q, k, v):
    """The arguments `backward` takes for a cotangent of ones' scale: (q, k, v, dO, lse, delta), the
    residuals from the forward on whole operands."""
    s = (q @ k.T) * WIDTH ** -0.5
    lse = jax.nn.logsumexp(s, axis=-1)
    out = jnp.exp(s - lse[:, None]) @ v
    do = jnp.cos(out)
    return q, k, v, do, lse, jnp.sum(do * out, axis=-1)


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
