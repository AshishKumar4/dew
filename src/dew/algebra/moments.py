"""Central-moment declarations and algebra-level tiled consumer (`dew.algebra.derive`, docs/design/algebra.md
§1.4, §6.9): weighted and masked mean/variance and bilinear covariance walks derived through
Chan-Golub-LeVeque merge rules, producing finite variance and covariance across arbitrarily shifted data and
disjoint partials."""

from __future__ import annotations

import functools
import math
from dataclasses import replace
from typing import Literal

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from dew.algebra import derive, engine, ratios, walks, windows
from dew.algebra.forms import Derived, WalkLaw
from dew.nn.derivatives import Realization, Statement, bind, marked, straight_through
from dew.nn.float_bits import raw_fields, stored_zero, widened_exactly
from dew.nn.kernels import generation

SATURATION = engine.Saturation(growth=64, depth=4)
"""Derivation limits for central-moment walks."""


def _present(w: jax.Array, *values: jax.Array) -> jax.Array:
    """Keep a finite observation even at zero weight, for its one-sided derivative."""
    zero = stored_zero(w) if jnp.issubdtype(w.dtype, jnp.floating) else w == 0
    nonfinite = functools.reduce(jnp.logical_or, (~jnp.isfinite(value) for value in values))
    return ~(zero & nonfinite)


def _observed(present: jax.Array, *values: jax.Array) -> tuple[jax.Array, ...]:
    return tuple(jnp.where(present, value, jnp.zeros_like(value)) for value in values)


def _denominator(w: jax.Array, kept: jax.Array, present: jax.Array) -> jax.Array:
    # Broadcasting one weight across the reduction still counts it only once in a direct call.
    if w.shape[-1] != kept.shape[-1]:
        kept, = _observed(jnp.any(present, axis=-1, keepdims=True), w)
    return _nonzero(jnp.sum(kept, axis=-1))


def _nonzero(count: jax.Array) -> jax.Array:
    """`count` where it is positive, else one: a row of no weight's denominator, its sums zero."""
    return jnp.where(count > 0, count, jnp.ones_like(count))


def _mean(x, w, denominator):
    return jnp.sum(w * x, axis=-1) / denominator


def _variance(x, w, mean, denominator):
    diff = x - mean[..., None]
    return jnp.sum(w * diff * diff, axis=-1) / denominator


def _weighted_moments_with_total(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Weighted `(mean, variance, total_weight)` of `x` along its last axis under nonnegative `w`."""
    n = jnp.sum(w, axis=-1)
    safe_n = _nonzero(n)
    mean = _mean(x, w, safe_n)
    return mean, _variance(x, w, mean, safe_n), n


def _weighted_moments_written(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
    present = _present(w, x)
    x, kept = _observed(present, x, w)
    denominator = _denominator(w, kept, present)
    mean = _mean(x, kept, denominator)
    return mean, _variance(x, kept, mean, denominator)


def _weighted_runtime(x, w):
    if not w.ndim or not x.size or not w.size:
        return _weighted_moments_written(x, w)
    x = jnp.atleast_1d(x)
    singleton = w.shape[-1] == 1 and x.shape[-1] != 1
    return _with_tiny_weights(x, w, _weighted_moments_written, dtype=_floating_dtype(x, w),
                              singleton=singleton)


_weighted = marked(WalkLaw(law=_weighted_moments_written, weight=1), _weighted_runtime)


def weighted_moments(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Weighted (mean, variance) along the last axis, zero for a row with no weight.

    Stored subnormal weights on finite rows participate in the same ratio and its derivatives.
    """
    return _weighted(jnp.asarray(x), jnp.asarray(w))


def masked_moments(x: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Masked unweighted `(mean, variance)` of `x` along its last axis over boolean `mask`, zero where
    every entry is masked out."""
    safe_n = _nonzero(jnp.sum(mask.astype(x.dtype), axis=-1))
    mean = jnp.sum(jnp.where(mask, x, jnp.zeros_like(x)), axis=-1) / safe_n
    # Mask before any nonlinear operation can make its pullback multiply an inactive infinity.
    diff = jnp.where(mask, x - mean[..., None], jnp.zeros_like(x))
    m2 = jnp.sum(jax.lax.square(diff), axis=-1)
    return mean, m2 / safe_n


def _covariance(x, y, w, mean_x, mean_y, denominator):
    dx = x - mean_x[..., None]
    dy = y - mean_y[..., None]
    return jnp.sum(w * dx * dy, axis=-1) / denominator


def _weighted_cov_with_total(
    x: jax.Array, y: jax.Array, w: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Weighted `(mean_x, mean_y, covariance, total_weight)` of `(x, y)` along their last axis."""
    n = jnp.sum(w, axis=-1)
    safe_n = _nonzero(n)
    mean_x, mean_y = _mean(x, w, safe_n), _mean(y, w, safe_n)
    return mean_x, mean_y, _covariance(x, y, w, mean_x, mean_y, safe_n), n


def weighted_covariance(x: jax.Array, y: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Weighted `(mean_x, mean_y, covariance)` of `(x, y)` along their last axis under nonnegative `w`.

    Each returned mean has its own marginal mask and shape. The covariance's centers and weight
    derivatives exclude a missing pair.
    """
    present = _present(w, x, y)
    paired_x, paired_y, kept = _observed(present, x, y, w)
    denominator = _denominator(w, kept, present)

    def marginal(value):
        live = _present(w, value)
        observed, weights = _observed(live, value, w)
        return _mean(observed, weights, _denominator(w, weights, live))

    def paired_center(value, observed):
        if jnp.broadcast_shapes(value.shape, w.shape)[-1] == observed.shape[-1]:
            return _mean(observed, kept, denominator)
        # A singleton walked extent keeps its original normalization even when its partner
        # broadcasts it to more cells. Only a pair that is present can contribute its weight.
        observed_slot, weights = _observed(jnp.any(present, axis=-1, keepdims=True), value, w)
        return _mean(observed_slot, weights, denominator)

    center_x, center_y = paired_center(x, paired_x), paired_center(y, paired_y)
    return marginal(x), marginal(y), _covariance(paired_x, paired_y, kept, center_x, center_y, denominator)


def _reduction(kind: Literal["weighted", "masked", "covariance"], rank: int, *,
               with_total: bool = False) -> derive.Reduction:
    """Build one `derive.Reduction` for `kind` over `rank`-D arrays walked along their last axis, optionally
    exposing total weight `n` as the final declared output (reusing the same reduction contract)."""
    axes = (*(f"d{i}" for i in range(rank - 1)), "walked")
    if kind == "weighted":
        fn = _weighted_moments_with_total if with_total else _weighted_moments_written
        return derive.Reduction(fn, {"x": axes, "w": axes}, walked="walked", ranges={"w": (0.0, math.inf)})
    if kind == "masked":
        return derive.Reduction(masked_moments, {"x": axes, "mask": axes}, walked="walked")
    if kind == "covariance":
        fn = _weighted_cov_with_total if with_total else weighted_covariance
        return derive.Reduction(fn, {"x": axes, "y": axes, "w": axes}, walked="walked",
                                ranges={"w": (0.0, math.inf)})
    raise ValueError(f"unknown central-moment declaration kind: {kind!r}")


@functools.cache
def declaration(kind: Literal["weighted", "masked", "covariance"], rank: int = 2) -> derive.Reduction:
    """A `derive.Reduction` over the last axis; weighted monoids expect zero or normal weights.

    The runtime `weighted_moments` and `chunked_moments` also accept subnormal weights.
    """
    return _reduction(kind, rank, with_total=False)


@functools.cache
def derived(kind: Literal["weighted", "masked", "covariance"], rank: int = 2, *,
            accurate: bool = False) -> Derived:
    """Derived `(init, step, merge, finish)` forms for `declaration(kind, rank)`."""
    return walks.derive(declaration(kind, rank), accurate=accurate, saturation=SATURATION)


@functools.cache
def _derived_with_total(kind: Literal["weighted", "covariance"], rank: int = 2) -> Derived:
    """Derived forms exposing total weight `n` as the final declared output (no extra reduction slot)."""
    return walks.derive(_reduction(kind, rank, with_total=True), accurate=False, saturation=SATURATION)


def _tiled(operands: dict[str, jax.Array], tile: int) -> dict[str, jax.Array]:
    """Broadcast `operands` to one rank >= 1 shape and reshape `(..., n_tiles * tile)` to
    `(n_tiles, ..., tile)` so scans and vmapped tree merges trace one tile body."""
    arrays = jnp.broadcast_arrays(*operands.values())
    common = dict(zip(operands, arrays, strict=True))
    shape = arrays[0].shape
    length = shape[-1]
    if tile <= 0 or length <= 0 or length % tile != 0:
        raise ValueError(f"walked extent {length} must be a positive multiple of tile {tile}")
    n_tiles = length // tile
    leading = shape[:-1]
    return {name: jnp.moveaxis(value.reshape(*leading, n_tiles, tile), -2, 0)
            for name, value in common.items()}


def _eval_derived(forms: Derived, tiled: dict[str, jax.Array], mode: Literal["walk", "merge"]):
    from dew.nn.sharding import explicit_spec

    first = {name: tile_stack[0] for name, tile_stack in tiled.items()}
    shapes = {name: (value.shape, value.dtype) for name, value in first.items()}
    empty = forms.init(shapes)
    placed = explicit_spec(first["x"])
    if placed is not None and placed.spec[-1] is None:
        state_spec = jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(*placed.spec[:-1]))
        empty = jax.tree.map(lambda value: jax.sharding.reshard(value, state_spec), empty)
    if mode == "walk":
        state, _ = jax.lax.scan(lambda carry, chunk: (forms.step(carry, chunk), None), empty, tiled)
        return forms.finish(state, first, shapes=shapes)
    partials = jax.vmap(lambda chunk: forms.step(empty, chunk))(tiled)
    while partials[0].shape[0] > 1:
        count = partials[0].shape[0]
        limit = 2 * (count // 2)
        left = jax.tree.map(lambda state, end=limit: state[:end:2], partials)
        right = jax.tree.map(lambda state, end=limit: state[1:end:2], partials)
        merged = jax.vmap(lambda a, b: forms.merge(a, b, shapes=shapes))(left, right)
        if count % 2:
            tail = jax.tree.map(lambda state: state[-1:], partials)
            merged = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), merged, tail)
        partials = merged
    final = jax.tree.map(lambda state: state[0], partials)
    return forms.finish(final, first, shapes=shapes)


def _weighted_sum(*indices: int) -> ratios.Summed:
    return ratios.Summed(((1.0, tuple(("v", index) for index in indices)),), reduced=True)


def _safe_mass(weight: int) -> ratios.Summed:
    # Keep each appearance of the weight as the same Ratio operand so its transpose cancels before landing.
    return ratios.Summed((*_weighted_sum(weight, weight + 1).terms, (1.0, (("v", weight + 2),))),
                         reduced=True)


_MEAN_FORM = ratios.Ratio(_weighted_sum(0, 1).terms, _safe_mass(1).terms, 0,
                         reduced=True, units=windows.Units(), track_directions=True)


def _covariance_form(second: int, weight: int) -> ratios.Ratio:
    """Covariance about a fixed anchor: P/D - R Sx Sy/D³, where P sums w cx cy, Sx and Sy sum the
    weighted centers, D is the safe mass and R = 2D - sum(w). For positive mass R = D, so this is the
    usual centered covariance; at zero mass D = 1 and this is the declaration's denominator-one polynomial.
    One form holds both cases and all correction products until their sum lands."""
    mass = _safe_mass(weight)
    correction = ratios.Summed((*_weighted_sum(weight, weight + 3).terms,
                                (2.0, (("v", weight + 2),))), reduced=True)
    joint, sx, sy = _weighted_sum(0, second, weight), _weighted_sum(0, weight), _weighted_sum(second, weight)
    return ratios.Ratio((), mass.terms, 0, reduced=True, units=windows.Units(), power=3,
                        products=((1.0, (joint, mass, mass)), (-1.0, (sx, sy, correction))),
                        track_directions=True)


_COV_FORM = _covariance_form(1, 2)
_VAR_FORM = _covariance_form(0, 1)
_STORED_MEAN = replace(_MEAN_FORM, store_subnormal=True)
_STORED_VARIANCE = replace(_VAR_FORM, store_subnormal=True)


def _subnormal_rows(x, w):
    _, _, biased, field = raw_fields(w)
    valid_x, valid_w = _observed(_present(w, x), x, w)
    finite = jnp.isfinite(valid_x) & jnp.isfinite(valid_w)
    tiny = jnp.broadcast_to((biased == 0) & (field != 0), finite.shape)
    return jnp.any(tiny, axis=-1) & jnp.all(finite, axis=-1)


@custom_vmap
def _any_subnormal(rows):
    return jnp.any(rows)


@_any_subnormal.def_vmap
def _batch_any_subnormal(size, batched, rows):
    del size, batched
    # There is one rare-path choice for the whole batch, not one select per vmap element.
    return _any_subnormal(rows), False


def _partition_rows(rows, values):
    def split(rare, value):
        return jnp.where(rare, value, 0), jnp.where(rare, 0, value)

    def joined(rare, cotangents):
        # The two supports do not overlap. Select rather than add: FTZ can erase x + 0.
        return jnp.where(rare, *cotangents)

    return generation.linear_map(split, joined, rows, values)


def _select_placed(rare, special, normal):
    from dew.nn.sharding import explicit_placement

    # A singleton row can carry an explicit partition in the written walk even when
    # the ratio's shape-only broadcast would leave it replicated.
    placement = explicit_placement(jax.typeof(normal))
    choice = rare
    if placement is not None:
        if jax.typeof(special).sharding != placement:
            special = jax.sharding.reshard(special, placement)
        if jax.typeof(rare).sharding != placement:
            choice = jax.sharding.reshard(rare, placement)
    return jnp.where(choice, special, normal)


def _with_tiny_weights(x, w, ordinary, *, dtype, singleton: bool):
    if ((not x.ndim and not w.ndim) or not jnp.issubdtype(w.dtype, jnp.floating)
            or not jnp.issubdtype(dtype, jnp.floating)):
        return ordinary(x, w)
    x, w = jnp.atleast_1d(x), jnp.atleast_1d(w)
    rare = _subnormal_rows(x, w)
    row = rare[..., None]
    x_b, w_b = (jnp.broadcast_to(value, (*rare.shape, value.shape[-1])) for value in (x, w))
    exact_x, ordinary_x = _partition_rows(row, x_b)
    exact_w, ordinary_w = _partition_rows(row, w_b)
    kept = ordinary(ordinary_x, ordinary_w)

    def choose(exact_x, exact_w, rare, kept):
        exact = _exact_weighted(exact_x, exact_w, rare, dtype, singleton=singleton)
        return jax.tree.map(lambda special, normal: _select_placed(rare, special, normal), exact, kept)

    return jax.lax.cond(_any_subnormal(rare), choose, lambda _ex, _ew, _r, normal: normal,
                        exact_x, exact_w, rare, kept)


def _exact_weighted(x, w, rare, dtype, *, singleton: bool):
    """Unlanded weighted mean and variance for the live rows; a safe unit mass elsewhere."""
    valid = _present(w, x)
    x, = _observed(valid, x)
    w_valid = jnp.any(valid, axis=-1, keepdims=True) if w.shape[-1] != x.shape[-1] else valid
    w, = _observed(w_valid, w)
    work = _working_dtype(dtype)
    x, w = (jnp.moveaxis(widened_exactly(value, work), -1, 0) for value in (x, w))
    count = max(x.shape[0], w.shape[0])
    first = (jnp.arange(count) == 0).reshape((count,) + (1,) * rare.ndim)
    present = (rare & first if singleton else rare[None]).astype(work)
    unit = (~rare & first).astype(work)
    sign = jnp.where(present != 0, jnp.ones_like(present), -jnp.ones_like(present))
    mean = ratios.ratio([x, w, present, unit], _STORED_MEAN)
    variance = ratios.ratio([x, w, present, unit, sign], _STORED_VARIANCE)
    return _cast_back((mean, variance), work, dtype)


def _streamed_ratios(x: jax.Array, y: jax.Array, w: jax.Array, mu_x: jax.Array, mu_y: jax.Array,
                     has_mass: jax.Array, *, rare: jax.Array | None = None,
                     store_subnormal: bool = False) -> tuple:
    """The walk's means and covariance as one unlanded `ratios.Ratio` each over the values centered on its own
    means `mu_x` and `mu_y` (held still: `straight_through`, so every derivative is the values'), both `n > 0`
    and `n == 0` boundaries in one form; the means' each less its anchor, the two of a covariance one ratio
    of their columns side by side. Its derivatives at every order are the algebra's of the ratios
    (`ratios._ratio_jvp`), each formed once and unlanded."""
    shape = tuple(int(size) for size in jnp.broadcast_shapes(x.shape, y.shape, w.shape))
    x0 = jnp.moveaxis(jnp.broadcast_to(x, shape), -1, 0)
    same_xy = x is y and mu_x is mu_y
    y0 = x0 if same_xy else jnp.moveaxis(jnp.broadcast_to(y, shape), -1, 0)
    w0 = jnp.moveaxis(jnp.broadcast_to(w, shape), -1, 0)
    pos = has_mass[None]
    unit0 = (jnp.arange(shape[-1]) == 0).reshape((shape[-1],) + (1,) * (len(shape) - 1)).astype(w0.dtype)
    present = pos.astype(w0.dtype)
    unit = jnp.where(pos, 0.0, unit0)
    sign = jnp.where(pos, jnp.ones_like(present), -jnp.ones_like(present))

    # A fixed anchor preserves translation invariance at every derivative order, without subtracting a
    # rounded mean tangent from each sample. `straight_through` keeps the tangent and transpose equal to
    # the identity, avoiding a two-branch `where` pullback whose `x + 0` flushes subnormals on FTZ.
    def centered(vals0: jax.Array, mu: jax.Array) -> jax.Array:
        anchor = jax.lax.stop_gradient(mu)[None]
        shifted = vals0 - anchor
        uncentered = jnp.any(jnp.isinf(shifted), axis=0, keepdims=True)
        if rare is not None:
            uncentered = uncentered | rare[None]
        return straight_through(vals0, jax.lax.stop_gradient(jnp.where(uncentered, vals0, shifted)))

    cx0 = centered(x0, mu_x)
    if same_xy:
        mean_form = _STORED_MEAN if store_subnormal else _MEAN_FORM
        var_form = _STORED_VARIANCE if store_subnormal else _VAR_FORM
        mean = ratios.ratio([cx0, w0, present, unit], mean_form)
        return mean, mean, ratios.ratio([cx0, w0, present, unit, sign], var_form)
    cy0 = centered(y0, mu_y)
    means = ratios.ratio([jnp.stack((cx0, cy0), axis=-1), w0[..., None], present[..., None], unit[..., None]],
                         _MEAN_FORM)
    return means[..., 0], means[..., 1], ratios.ratio([cx0, cy0, w0, present, unit, sign], _COV_FORM)


def _chunked_weighted_primal(
    x: jax.Array, w: jax.Array, rare: jax.Array, tile: int,
    mode: Literal["walk", "merge"], subnormal: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    tiled = _tiled({"x": x, "w": w}, tile)
    mean, var, n = _eval_derived(_derived_with_total("weighted", tiled["x"].ndim - 1), tiled, mode)
    has_mass = n > 0
    if not subnormal:
        return mean, var, has_mass

    def replace_subnormal(x, w, rare, mean, var, has_mass):
        row = rare[..., None]
        exact_x = jnp.where(row, x, 0)
        exact_w = jnp.where(row, w, 0)
        exact_mean, exact_var = _exact_weighted(exact_x, exact_w, rare, x.dtype, singleton=False)
        return (_select_placed(rare, exact_mean, mean),
                _select_placed(rare, exact_var, var),
                _select_placed(rare, jnp.ones_like(has_mass), has_mass))

    return jax.lax.cond(_any_subnormal(rare), replace_subnormal,
                        lambda _x, _w, _r, m, v, mass: (m, v, mass),
                        x, w, rare, mean, var, has_mass)


def _weighted_value(x, w, rare, tile: int, mode: Literal["walk", "merge"], subnormal: bool):
    """The weighted walk's mean, variance and mass, its mass a float (1 where the row holds weight), so every
    output of its rule has a tangent's type."""
    mean, var, has_mass = _chunked_weighted_primal(x, w, rare, tile, mode, subnormal)
    return mean, var, has_mass.astype(mean.dtype)


def _weighted_meaning(x, w, rare, tile: int, mode: Literal["walk", "merge"], subnormal: bool, *, value):
    """The weighted walk's mean and variance as ratios of the values centered on its own mean (`value`'s, held
    still: `_streamed_ratios`), its mass as walked."""
    del tile, mode
    mean, var, mass = value
    centered, _, variance = _streamed_ratios(x, x, w, mean, mean, mass > 0, rare=rare if subnormal else None,
                                             store_subnormal=subnormal)
    return mean + centered, variance, mass


_weighted_rule = bind(Statement("test_the_weighted_moments_walk_holds_every_order", meaning=_weighted_meaning,
                                nondiff_argnums=(3, 4, 5), reads_value=True),
                      Realization(_weighted_value))


def _run_chunked_weighted(x, w, rare, tile: int, mode: Literal["walk", "merge"], subnormal: bool):
    """The weighted walk's mean, variance and whether each row holds weight: its value the chunked walk's,
    every derivative the algebra's of its ratios at the walk's own mean (`_weighted_rule`)."""
    mean, var, mass = _weighted_rule(x, w, rare, tile, mode, subnormal)
    return mean, var, mass > 0




def _chunked_cov_primal(
    x: jax.Array, y: jax.Array, w: jax.Array, tile: int, mode: Literal["walk", "merge"],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    tiled = _tiled({"x": x, "y": y, "w": w}, tile)
    mean_x, mean_y, cov, n = _eval_derived(_derived_with_total("covariance", tiled["x"].ndim - 1),
                                           tiled, mode)
    return mean_x, mean_y, cov, n > 0


def _cov_value(x, y, w, tile: int, mode: Literal["walk", "merge"]):
    """The covariance walk's means, covariance and mass, its mass a float (`_weighted_value`'s account)."""
    mean_x, mean_y, cov, has_mass = _chunked_cov_primal(x, y, w, tile, mode)
    return mean_x, mean_y, cov, has_mass.astype(cov.dtype)


def _cov_meaning(x, y, w, tile: int, mode: Literal["walk", "merge"], *, value):
    """The covariance walk's means and covariance as ratios of the values centered on its own means
    (`_weighted_meaning`'s account)."""
    del tile, mode
    mean_x, mean_y, _, mass = value
    centered_x, centered_y, cov = _streamed_ratios(x, y, w, mean_x, mean_y, mass > 0)
    return mean_x + centered_x, mean_y + centered_y, cov, mass


_cov_rule = bind(Statement("test_the_covariance_merge_holds_every_order", meaning=_cov_meaning,
                           nondiff_argnums=(3, 4), reads_value=True),
                 Realization(_cov_value))


def _run_chunked_cov(x, y, w, tile: int, mode: Literal["walk", "merge"]):
    """The covariance walk's means, covariance and whether each row holds weight (`_cov_rule`,
    `_run_chunked_weighted`'s account)."""
    mean_x, mean_y, cov, mass = _cov_rule(x, y, w, tile, mode)
    return mean_x, mean_y, cov, mass > 0


def _floating_dtype(*arrays: jax.Array):
    dtype = jnp.result_type(*arrays)
    return dtype if jnp.issubdtype(dtype, jnp.floating) else jnp.result_type(dtype, jnp.float32)


def _working_dtype(dtype):
    """Accumulation dtype for central-moment walks: at least float32 so narrow 16-bit inputs do not trigger
    implicit widen-reduce-narrow casts inside `jnp.sum`."""
    return jnp.promote_types(dtype, jnp.float32)


def _cast_back(outputs, work, out_dtype):
    return outputs if work == out_dtype else jax.tree.map(lambda value: value.astype(out_dtype), outputs)


def chunked_moments(x: jax.Array, w: jax.Array, *, tile: int,
                    mode: Literal["walk", "merge"] = "merge") -> tuple[jax.Array, jax.Array]:
    """Compute weighted or boolean-masked `(mean, variance)` of `x` along its last axis in `tile`-wide chunks
    using derived Chan-Golub-LeVeque forms (`mode="walk"` via `lax.scan`, `mode="merge"` via vmapped
    pairwise tree reduction). Operands broadcast to a common shape of rank >= 1 and positive walked extent
    divisible by `tile`; non-boolean weights must be nonnegative and promote with `x` to a floating dtype
    (accumulated in at least float32 for narrow float16/bfloat16 inputs and cast back)."""
    x_arr, w_arr = jnp.asarray(x), jnp.asarray(w)
    if w_arr.dtype == jnp.bool_:
        out_dtype = _floating_dtype(x_arr)
        work = _working_dtype(out_dtype)
        tiled = _tiled({"x": x_arr.astype(work), "mask": w_arr}, tile)
        if not tiled["x"].size:
            return _cast_back(masked_moments(tiled["x"][0], tiled["mask"][0]), work, out_dtype)
        finished = _eval_derived(derived("masked", tiled["x"].ndim - 1), tiled, mode)
        return _cast_back(finished, work, out_dtype)
    out_dtype = _floating_dtype(x_arr, w_arr)
    work = _working_dtype(out_dtype)
    subnormal = bool(jnp.issubdtype(w_arr.dtype, jnp.floating) and jnp.issubdtype(out_dtype, jnp.floating))
    x_obs, w_obs = _observed(_present(w_arr, x_arr), x_arr, w_arr)
    rare = (_subnormal_rows(x_obs, w_obs) if subnormal and x_obs.ndim >= 1
            else jnp.zeros(x_obs.shape[:-1], jnp.bool_))
    x_work, w_work = widened_exactly(x_obs, work), widened_exactly(w_obs, work)
    walked = _run_chunked_weighted(x_work, w_work, rare, tile, mode, subnormal)[:2]
    return _cast_back(walked, work, out_dtype)


def chunked_covariance(x: jax.Array, y: jax.Array, w: jax.Array, *, tile: int,
                       mode: Literal["walk", "merge"] = "merge") -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute weighted `(mean_x, mean_y, covariance)` of `(x, y)` along their last axis in `tile`-wide
    chunks using derived Chan-Golub-LeVeque forms. Operands broadcast to a common shape of rank >= 1 and
    positive walked extent divisible by `tile`, with nonnegative `w` promoted to one floating dtype
    (accumulated in at least float32 for narrow float16/bfloat16 inputs and cast back)."""
    x_arr, y_arr, w_arr = jnp.asarray(x), jnp.asarray(y), jnp.asarray(w)
    out_dtype = _floating_dtype(x_arr, y_arr, w_arr)
    work = _working_dtype(out_dtype)
    x_arr, y_arr, w_arr = _observed(_present(w_arr, x_arr, y_arr), x_arr, y_arr, w_arr)
    return _cast_back(_run_chunked_cov(x_arr.astype(work), y_arr.astype(work), w_arr.astype(work), tile,
                                       mode)[:3], work, out_dtype)
