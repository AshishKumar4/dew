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
from jax.custom_derivatives import SymbolicZero

from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import contracted, declared_tangent
from dew.nn.kernels import generation
from dew.nn.kernels.templates import axes as side_axes
from dew.nn.sharding import (
    concrete_mesh,
    explicit_spec,
    placed_zeros,
    summed_to,
    unbroadcast,
    varying_like,
)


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
    transpose = _Transpose(run, rows.shape, frozenset(jax.typeof(rows).mat.varying), explicit_spec(rows),
                           raised)

    def apply(residuals, moving):
        scale, sizes, ran, _ = residuals
        if finished is not None:
            return finished(moving.astype(jnp.bfloat16), *ran, scale, sizes)
        product = run(moving.astype(jnp.bfloat16), *ran)
        return owed_product(product, per_row(scale, sizes, product.shape[0]), owed)

    def pullback(residuals, cotangent):
        scale, sizes, ran, anchor = residuals
        scale = per_row(scale, sizes, cotangent.shape[0]).astype(jnp.float32)
        return transpose.paired(ran, anchor, (cotangent.astype(jnp.float32),), (scale,)).astype(rows.dtype)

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
    """`factored`'s transpose of `run` at rows of `shape`, typed as the rows are (`held`, their manual axes;
    `placed`, their explicit placement), its products owing `2**raised`."""
    run: Callable
    shape: tuple
    held: frozenset
    placed: jax.sharding.NamedSharding | None
    raised: int

    @functools.cached_property
    def paired(self) -> Callable:
        """`paired(ran, anchor, cotangents, scales)`: the transpose of the sum of the pairs' products
        (`combined`), its derivative each perturbed operand's term a pair of the same sum
        (`_paired_tangent`), every order declared (`Protected`)."""
        return contracted("test_a_ternary_weight_product_holds_every_order")(
            declared_tangent(Protected(), self._paired_value, self._paired_tangent, nondiff_argnums=(0, 1),
                             symbolic_zeros=True))

    def _paired_value(self, ran, anchor, cotangents, scales):
        return self.combined(tuple(zip(cotangents, scales, strict=True)), ran, anchor)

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
        # The pullback at zeros typed as the rows are: placed, and varying as the cotangent's partials do.
        zeros = placed_zeros(self.shape, jnp.bfloat16, self.placed, anchor)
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

    def _paired_tangent(self, ran, anchor, primals, tangents):
        """The pair sum's derivative: bilinear in each pair's cotangent and scale, each perturbed operand's
        term a pair of the same sum (`paired` again, so every order's derivative is declared), as a linear
        map of the moving tangents
        whose residuals carry every array it reads and whose transpose is the product's own (`adjoint`),
        so reverse mode over it takes no branch of the moving tangents'."""
        cotangents, scales = primals
        value = self.paired(ran, anchor, cotangents, scales)
        # Each live tangent's slot: a pair whose cotangent moves (its scale held), or whose scale does.
        slots = [(moves_cotangent, index)
                 for index, pair in enumerate(zip(*tangents, strict=True))
                 for moves_cotangent, tangent in zip((True, False), pair, strict=True)
                 if not isinstance(tangent, SymbolicZero)]
        if not slots:
            return value, jnp.zeros_like(value)
        moving = tuple(tangents[0 if cotangent else 1][index] for cotangent, index in slots)

        def apply(residuals, moving):
            ran, anchor, cotangents, scales = residuals
            pairs = [(each, scales[index]) if cotangent else (cotangents[index], each)
                     for (cotangent, index), each in zip(slots, moving, strict=True)]
            return self.paired(ran, anchor, *map(tuple, zip(*pairs, strict=True)))

        def adjoint(residuals, rows):
            # The rows' map's transpose: their product (`factored`'s apply) times the held operand of each
            # slot's pair, summed to the moving one's shape and typed and placed as it is.
            ran, _, cotangents, scales = residuals
            product = self.run(rows.astype(jnp.bfloat16), *ran).astype(jnp.float32)
            terms = []
            for cotangent, index in slots:
                held, like = (scales[index], cotangents[index]) if cotangent else (cotangents[index],
                                                                                    scales[index])
                terms.append(_placed_like(unbroadcast(owed_product(product, held, 2.0 ** self.raised),
                                                      jnp.shape(like)), like))
            return tuple(terms)

        # Its joint derivative in the moving tangents and the residuals the declared pair sum's own
        # (`traced_tangent`: terms that cancel across them meet in one sum), its type the primal's.
        return value, generation.linear_map(apply, adjoint, (ran, anchor, cotangents, scales), moving,
                                            out_aval=jax.typeof(value).to_tangent_aval(), traced_tangent=True)


def _placed_like(value: jax.Array, like: jax.Array) -> jax.Array:
    """`value` typed as `like` is (a cotangent of a broadcast product of it, a chunk of the gradient it is):
    summed over each manual axis it varies over that `like` does not (`sharding.summed_to`), and placed as
    `like`'s type places it on an Explicit mesh, a replicated one's too (`sharding.explicit_placement`),
    by its sharding itself, so no mesh context need hold it."""
    return _placed(summed_to(value, like), jax.typeof(like).sharding)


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
    if held.mesh.explicit_axes and any(entry is not None for entry in held.spec):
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
