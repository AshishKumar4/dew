"""A packed matrix's product times its scales, `run(rows) * factor * owed` (`factored`): the packed products'
(`gemm.nvfp4_product`, `ternary.ternary_weight_product`), ledger rows 1464, 12392 and 12403."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from dew.nn.kernels import axes as side_axes, generation
from dew.nn.sharding import concrete_mesh, explicit_spec, placed_zeros, summed_to, unbroadcast, varying_like


def factored(run: Callable, operands: tuple, factor: jax.Array, rows: jax.Array, *,
             groups: jax.Array | None = None, owed: float = 1.0,
             finished: Callable | None = None) -> jax.Array:
    """`run(rows as bf16, *operands) * factor * owed`, linear in `rows`: `run` a product of bf16 rows,
    `factor` a packed matrix's fp32 scales broadcast against its output (`formats.scale_factor`, an NVFP4
    matrix's tensor scale): one a row's, one a column's, one an entry's or one for all; with `groups` (the
    group sizes of the output's rows), one a group's (`[groups]`) or one a group's column (`[groups,
    width]`), which each row takes from its group (`per_row`). `owed` is a power of two the product owes
    besides (an NVFP4 decode's, `bits.NVFP4_OWED`), applied last (`owed_product`). `finished`, where given,
    `run` with the factor and the owed power of two applied in its own finish (`finished(rows, *operands,
    factor, groups)`: a launch's epilogue, `gemm.nvfp4_product`'s), which the product runs in their place.
    Its transpose is the cotangent times its factor through `run`'s pullback, the factors' largest binade and
    the owed power of two joined after the pullback and its sum across devices (`_Transpose.combined`), so
    it is finite wherever the rows' gradient is (a tensor scale of 2**122 under the owed 2**8). A checked
    `shard_map`'s devices sum a cotangent only they vary over before its pullback, and their partials
    after."""
    raised = round(math.log2(owed))
    if owed != 2.0 ** raised or raised < 0:
        raise ValueError(f"a product's owed factor is a power of two of at least 1, not {owed}")
    transpose = _Transpose(run, rows.shape, jnp.dtype(rows.dtype), frozenset(jax.typeof(rows).mat.varying),
                           explicit_spec(rows), raised)

    def apply(residuals, moving):
        scale, sizes, ran, _ = residuals
        if finished is not None:
            return finished(moving.astype(jnp.bfloat16), *ran, scale, sizes)
        product = run(moving.astype(jnp.bfloat16), *ran)
        return owed_product(product, per_row(scale, sizes, product.shape[0]), owed)

    # The rows' type read before the map's functions, which close over no traced value: a launch's body
    # holding the map keys its kernel across processes (`kept_lowerings._hook_key`).
    stored = rows.dtype

    def pullback(residuals, cotangent):
        scale, sizes, ran, anchor = residuals
        scale = per_row(scale, sizes, cotangent.shape[0]).astype(jnp.float32)
        return transpose.paired(ran, anchor, (cotangent.astype(jnp.float32),), (scale,)).astype(stored)

    # An Explicit placement of the rows kept as a residual of no rows (`rows[:0]`, no memory): an eager
    # pullback's allocations and transfers take its concrete devices (`sharding.placed_zeros`, `_placed`).
    anchor = None if transpose.placed is None else jax.lax.stop_gradient(rows[:0])
    return generation.linear_map(apply, pullback, (factor, groups, operands, anchor), rows)


def owed_product(product: jax.Array, factor: jax.Array, owed: float) -> jax.Array:
    """`product * factor * owed` in fp32, in that order: the owed power of two last, exact, so a factor near
    fp32's largest (a tensor scale of 2**122 under the owed 2**8) overflows only where the product's value
    does; the factor broadcast to the product (an epilogue's `[columns]` factor beside its tile)."""
    product, factor = jnp.broadcast_arrays(product, jnp.asarray(factor, product.dtype))
    scaled = product * factor
    return scaled * np.float32(owed) if owed != 1 else scaled


def per_row(factor: jax.Array, groups: jax.Array | None, rows: int) -> jax.Array:
    """`factor` as `rows` output rows take it: as it is without `groups`; with them, each row its group's
    (`side_axes.at_rows`, the one group-to-row mapping): `[groups]` a row's, `[rows, 1]`; `[groups, width]`
    a row's columns', `[rows, width]`."""
    if groups is None:
        return factor
    each = factor if jnp.ndim(factor) == 2 else factor[:, None]
    return side_axes.at_rows(each, (side_axes.GROUPS, 'columns'), groups, rows)


@dataclasses.dataclass(frozen=True)
class _Transpose:
    """`factored`'s transpose of `run` at rows of `shape` and `dtype`, typed as the rows are (`held`, their
    manual axes; `placed`, their explicit placement), its products owing `2**raised`."""
    run: Callable
    shape: tuple
    dtype: np.dtype
    held: frozenset
    placed: jax.sharding.NamedSharding | None
    raised: int

    def paired(self, ran, anchor, cotangents: tuple, scales: tuple) -> jax.Array:
        """The transpose of the sum of the pairs' products (`combined`), bilinear in the cotangents and the
        scales (`generation.bilinear_map`, `run`'s operands and the rows' anchor its held residuals): every
        order's derivative the same sum at the perturbed operands' directions; each transpose the rows'
        product times the other operand, placed as the moved operand (`_adjoint`)."""
        cotangent_types, scale_types = tuple(map(jax.typeof, cotangents)), tuple(map(jax.typeof, scales))

        def apply(residuals, cotangents, scales):
            ran, anchor = residuals
            return self.combined(tuple(zip(cotangents, scales, strict=True)), ran, anchor)

        def pull_cotangents(residuals, scales, rows):
            return self._adjoint(residuals[0], rows, scales, cotangent_types)

        def pull_scales(residuals, cotangents, rows):
            return self._adjoint(residuals[0], rows, cotangents, scale_types)

        return generation.bilinear_map(apply, pull_cotangents, pull_scales, (ran, anchor), tuple(cotangents),
                                       tuple(scales))

    def _adjoint(self, ran, rows, held: tuple, types: tuple) -> tuple:
        """The pair sum's transpose in one operand (`paired`): the rows' product (`run`) times each pair's
        `held` other operand and the owed power of two, summed to the moved operand's type (`types`) and
        placed as it is."""
        product = self.run(rows.astype(jnp.bfloat16), *ran).astype(jnp.float32)
        return tuple(_placed(summed_to(unbroadcast(owed_product(product, other, 2.0 ** self.raised),
                                                   like.shape), like), like.sharding)
                     for other, like in zip(held, types, strict=True))

    def operand_axes(self, ran) -> frozenset:
        """The manual axes the product's own operands, its rows and its matrix's, vary over."""
        return self.held.union(*(jax.typeof(leaf).mat.varying for leaf in jax.tree.leaves(ran)))

    def alone(self, ran, *values) -> tuple:
        """The axes `values` (a cotangent, a scale) vary over and the product's operands do not: there each
        device holds the same product, and its cotangent is summed before the pullback, as the plain
        transpose sums the cotangent of a product every device holds alike."""
        return tuple(sorted(frozenset().union(*(jax.typeof(value).mat.varying for value in values))
                            - self.operand_axes(ran)))

    def pulled(self, near, ran, anchor) -> tuple:
        """`near` pulled back through `run`, summed first over the axes it alone varies over, and the axes the
        partial varies over and the rows do not (each device's to sum after); its seed made where the rows
        are (`anchor`, theirs of no rows)."""
        before = self.alone(ran, near)
        near = jax.lax.psum(near, before) if before else near
        # The pullback at zeros typed as the rows are: in their dtype, so the rows' partial is formed in it
        # (fp32 rows' unrounded, two products' partials summed before their one rounding), placed, and
        # varying as the cotangent's partials do.
        zeros = placed_zeros(self.shape, self.dtype, self.placed, anchor)
        at = varying_like(zeros, near, *jax.tree.leaves(ran))
        out, pull = jax.vjp(lambda each: self.run(each, *ran), at)
        # The cotangent typed as the product is (a split column scale's product split as it is not: the
        # column-split witness).
        (partial,) = pull(_placed(near, jax.typeof(out).sharding, out))
        partial = partial.astype(jnp.float32)
        return partial, tuple(sorted(jax.typeof(partial).mat.varying - self.held))

    @staticmethod
    def summed(partial, excess):
        return jax.lax.psum(partial, excess) if excess else partial

    def combined(self, pairs, ran, anchor):
        """The transpose of the sum of `pairs`' products, each a cotangent times its factor and the owed power
        of two: the scales' largest binade (`_binade`, one across the devices that sum them) taken out of
        each before the products are summed and pulled back, and joined with the owed power of two after the
        pullback and its sum across devices, exactly, so no product of a cotangent and a scale passes fp32's
        largest before it."""
        binade = functools.reduce(jnp.maximum, [_binade(scale) for _, scale in pairs])
        near = functools.reduce(jnp.add, [cotangent * _times_power(scale, -binade)
                                          for cotangent, scale in pairs])
        return _times_power(self.summed(*self.pulled(near, ran, anchor)), binade + self.raised)


def _placed(value: jax.Array, sharding: jax.sharding.NamedSharding, anchor=None) -> jax.Array:
    """`value` placed at `sharding` (a type's), resharded under that sharding's own abstract mesh, so its
    placement holds outside any mesh context (one made at a type's sharding outside the
    context lost it), or run eagerly (`value` and `anchor` concrete arrays), put on `anchor`'s own devices;
    where `sharding` has no Explicit mesh and `value` does, whole on its own (a meshless cotangent's
    operand: as JAX's type check reads either)."""
    held = jax.typeof(value).sharding
    if sharding.mesh.explicit_axes:
        if held == sharding:
            return value
        # A concrete value (an uncommitted one's single device too) beside a concrete anchor: run eagerly.
        mesh = concrete_mesh(anchor)
        if not isinstance(value, Tracer) and mesh is not None:
            return jax.device_put(value, jax.sharding.NamedSharding(mesh, sharding.spec))
        with jax.sharding.use_abstract_mesh(sharding.mesh.abstract_mesh):
            return jax.sharding.reshard(value, sharding.spec)
    if held.mesh.explicit_axes and any(entry is not None for entry in held.spec.partitions):
        with jax.sharding.use_abstract_mesh(held.mesh.abstract_mesh):
            return jax.sharding.reshard(value, jax.sharding.PartitionSpec())
    return value



def _times_power(x: jax.Array, exponent: jax.Array) -> jax.Array:
    """`x * 2**exponent`, exact wherever the result is a normal float32: two multiplies by powers of two each
    within float32's normals (an exponent past one's, 2**130 the factor's binade and the owed 2**8)."""
    half = exponent // 2
    return x * _power(half) * _power(exponent - half)


def _power(exponent: jax.Array) -> jax.Array:
    """`2.0**exponent` in float32 from its bits, `exponent` (int32) within float32's normal binades."""
    return jax.lax.bitcast_convert_type((exponent.astype(jnp.int32) + 127) << 23, jnp.float32)


def _binade(factor: jax.Array) -> jax.Array:
    """The binade of `factor`'s largest magnitude (`jnp.frexp`'s exponent, 0 for none), alike on every device
    of a checked map it varies over: the factor divided by its power of two is at most 1."""
    _, binade = jnp.frexp(jnp.max(jnp.abs(factor), initial=0.0))
    axes = tuple(sorted(jax.typeof(factor).mat.varying))
    return jax.lax.pmax(varying_like(binade, factor), axes) if axes else binade
