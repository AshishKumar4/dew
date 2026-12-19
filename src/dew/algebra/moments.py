"""Central-moment declarations and algebra-level tiled consumer (`dew.algebra.derive`, docs/design/algebra.md
§1.4, §6.9): weighted and masked mean/variance and bilinear covariance walks derived through
Chan-Golub-LeVeque merge rules, producing finite variance and covariance across arbitrarily shifted data and
disjoint partials."""

from __future__ import annotations

import functools
import math
from typing import Literal

import jax
import jax.numpy as jnp

from dew.algebra import derive, engine, walks
from dew.algebra.forms import Derived, WalkLaw
from dew.nn.derivatives import Realization, Statement, bind, marked
from dew.nn.float_bits import stored_zero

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


def _weighted_moments_written(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
    present = _present(w, x)
    x, kept = _observed(present, x, w)
    denominator = _denominator(w, kept, present)
    mean = _mean(x, kept, denominator)
    return mean, _variance(x, kept, mean, denominator)


_weighted = marked(WalkLaw(law=_weighted_moments_written, weight=1), _weighted_moments_written)


def weighted_moments(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Weighted (mean, variance) along the last axis, zero for a row with no weight."""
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


@functools.cache
def declaration(kind: Literal["weighted", "masked", "covariance"], rank: int = 2) -> derive.Reduction:
    """A `derive.Reduction` for `kind` over `rank`-D arrays walked along their last axis; weighted monoids
    expect zero or normal weights."""
    axes = (*(f"d{i}" for i in range(rank - 1)), "walked")
    if kind == "weighted":
        return derive.Reduction(_weighted_moments_written, {"x": axes, "w": axes}, walked="walked",
                                ranges={"w": (0.0, math.inf)})
    if kind == "masked":
        return derive.Reduction(masked_moments, {"x": axes, "mask": axes}, walked="walked")
    if kind == "covariance":
        return derive.Reduction(weighted_covariance, {"x": axes, "y": axes, "w": axes}, walked="walked",
                                ranges={"w": (0.0, math.inf)})
    raise ValueError(f"unknown central-moment declaration kind: {kind!r}")


@functools.cache
def derived(kind: Literal["weighted", "masked", "covariance"], rank: int = 2, *,
            accurate: bool = False) -> Derived:
    """Derived `(init, step, merge, finish)` forms for `declaration(kind, rank)`."""
    return walks.derive(declaration(kind, rank), accurate=accurate, saturation=SATURATION)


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
    from dew.nn.sharding import explicit_placement, explicit_spec, spec_partitions, with_partitions

    first = {name: tile_stack[0] for name, tile_stack in tiled.items()}
    shapes = {name: (value.shape, value.dtype) for name, value in first.items()}
    empty = forms.init(shapes)
    placed = explicit_spec(first["x"])
    raw = explicit_placement(jax.typeof(first["x"]))
    if placed is not None and raw is not None and not raw.spec.unreduced:
        parts = spec_partitions(placed.spec, first["x"].ndim)
        if parts[-1] is None:
            state_spec = jax.sharding.NamedSharding(placed.mesh, with_partitions(raw.spec, parts[:-1]))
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
    return _weighted_walk("weighted", tile, mode)(x_arr, w_arr)


def chunked_covariance(x: jax.Array, y: jax.Array, w: jax.Array, *, tile: int,
                       mode: Literal["walk", "merge"] = "merge") -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute weighted `(mean_x, mean_y, covariance)` of `(x, y)` along their last axis in `tile`-wide
    chunks using derived Chan-Golub-LeVeque forms. Operands broadcast to a common shape of rank >= 1 and
    positive walked extent divisible by `tile`, with nonnegative `w` promoted to one floating dtype
    (accumulated in at least float32 for narrow float16/bfloat16 inputs and cast back)."""
    return _weighted_walk("covariance", tile, mode)(jnp.asarray(x), jnp.asarray(y), jnp.asarray(w))


@functools.cache
def _weighted_walk(kind: Literal["weighted", "covariance"], tile: int, mode: Literal["walk", "merge"]):
    """A weighted walk of `kind` in `tile`-wide chunks bound to its written law over the operands broadcast
    to one shape (`weighted_moments`, `weighted_covariance`): its value the derived walk's, its derivatives
    the law's at every order, so a tile of no weight keeps its observations' one-sided weight derivatives
    (the limit no walk's state holds where a side's count is zero)."""
    law = {"weighted": weighted_moments, "covariance": weighted_covariance}[kind]

    def walked(*operands):
        *values, w = operands
        out_dtype = _floating_dtype(*operands)
        work = _working_dtype(out_dtype)
        *observed, w = _observed(_present(w, *values), *values, w)
        names = ("x", "w") if kind == "weighted" else ("x", "y", "w")
        tiled = _tiled({name: value.astype(work) for name, value in zip(names, (*observed, w), strict=True)},
                       tile)
        return _cast_back(_eval_derived(derived(kind, tiled["x"].ndim - 1), tiled, mode), work, out_dtype)

    def written(*operands):
        out_dtype = _floating_dtype(*operands)
        work = _working_dtype(out_dtype)
        return _cast_back(law(*(value.astype(work) for value in jnp.broadcast_arrays(*operands))), work,
                          out_dtype)

    if kind == "weighted":
        return bind(Statement("test_the_weighted_moments_walk_holds_every_order", meaning=written),
                    Realization(walked))
    return bind(Statement("test_the_covariance_merge_holds_every_order", meaning=written),
                Realization(walked))
