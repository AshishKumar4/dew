"""A packed matrix's values made for one product, inside it and again inside its derivative
(`held_values`), so what a derivative holds is the matrix's own planes (row 14220), a stack's at a layer
that layer's alone (`layer_of`, row 21685); and the product a
declared arithmetic asks of one, which its own does not compute (`product.packed_declared`): the ordinary
product of the rows and its values under the declaration (`declared_product`, row 21626)."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike

from dew.nn.kernels.formats import NvFp4
from dew.nn.kernels.grouped_rows import layer_matrices


def held_values[Bank, Out](product: Callable[[jax.Array, jax.Array], Out], rows: jax.Array, bank: Bank,
                           values: Callable[[Bank], jax.Array], anchor: jax.Array | None = None) -> Out:
    """`product(rows, values(bank))`, the values of a packed `bank` (a tree of its planes) made of them for
    this product alone, once `anchor` is made (`launches.tied`: the rows where None), so no other product's
    decode of the bank is merged with it and its buffer spans no loop's passes; inside the product and again
    inside its derivative (`jax.checkpoint`, as `window._decoded_dot`'s): its derivative holds `rows` and
    `bank` alone, the bank packed, which a scan over layers forwards; made before it, the values were what the
    transpose read, and a scanned run training adapters over a frozen packed layer stacked every layer's in
    fp32 (row 14220). Run forward alone, the product's own program. Where `rows` are a tangent
    (`coded_rows._fp8_bank_tangent`'s), `anchor` is the primal rows they are a tangent of: a barrier joining a
    linear value to a constant one has no transpose."""
    from dew.nn.kernels import launches

    def made(rows: jax.Array, bank: Bank) -> Out:
        return product(rows, values(launches.tied(bank, rows if anchor is None else anchor)))

    return jax.checkpoint(made)(rows, bank)


def held_gemm(lhs: jax.Array, held: tuple, call: dict):
    """`gemm.gemm`'s `call` (its every keyword but its operands) again over a packed bank's values (`held`:
    `(bank, values, widened)`, `values(bank)` made by `held_values`), its rows and formed operand `widened`
    where given, cast inside the product, its derivative holding them as given: to an FP8 release's declared
    product's fp32, its values' dtype, where the call names no `compute` (a `compute` it did not name would
    refuse matrices beside it); as the call gives them elsewhere, a formed operand in the `compute` it
    names."""
    from dew.nn.kernels import gemm

    bank, values, widened = held
    if widened is None:
        return held_values(lambda rows, made: gemm.gemm(rows, made, **call), lhs, bank, values)
    applied = call.pop("applied")

    def product(rows: jax.Array, made: jax.Array):
        formed = None if applied is None else applied.astype(widened)
        return gemm.gemm(rows.astype(widened), made, applied=formed, **call)

    return held_values(product, lhs, bank, values)


def layer_of(matrix, paired, group_sizes, layer) -> tuple:
    """A stacked call's packed matrix and its `paired` one (none, a stack of its own, packed or a wide copy)
    at `layer`, as a call of `group_sizes` reads each (`grouped_rows.layer_matrices`: the one its groups
    share, else its first, one a group), every leaf alike, so a held call makes that layer's values alone,
    never the stack's, and takes no layer of its own (row 21685); both as they are where the call names no
    layer."""
    if layer is None:
        return matrix, paired
    matrix, paired, layer = layer_matrices(matrix, paired, group_sizes, layer)
    if layer is None:
        return matrix, paired
    groups = None if group_sizes is None else group_sizes.shape[0]

    def at(stack):
        return jax.tree.map(lambda leaf: jax.lax.dynamic_index_in_dim(
            jnp.asarray(leaf), layer, keepdims=False)[:groups], stack)

    return at(matrix), None if paired is None else at(paired)


def depth_major(matrix) -> jax.Array:
    """A packed matrix's staged values `[..., depth, width]`, which `stage_values` lays K-major."""
    return jnp.swapaxes(matrix.stage_values(), -1, -2)


def decoded_values(bank) -> jax.Array:
    """A packed matrix's values in fp32 (`[..., depth, width]`), each its stored value: an NVFP4 matrix's
    codes times their block's scale and its tensor scale (`NvFp4.values`); any other's decode (an FP8
    release's codes times their blocks' fp32 scales, an MXFP8 bank's times their exponents', a ternary
    matrix's codes times its scale, a window's weights' bits)."""
    return bank.values() if isinstance(bank, NvFp4) else bank.decoded(jnp.float32)


def declared_product(rows: jax.Array, bank, group_sizes: jax.Array | None = None,
                     gather: jax.Array | None = None, *, out_dtype, precision: PrecisionLike,
                     compute=jnp.float32, frozen: bool = True, interpret_on_cpu: bool = False) -> jax.Array:
    """The product `precision` declares of `rows` and a packed `bank`'s values (`decoded_values`), which its
    own product, each exact and summed in fp32, does not compute (`product.packed_declared`): the ordinary
    product (`gemm.gemm`, grouped by `group_sizes`, the rows `gather` names where given) under the
    declaration, forward and back, into `out_dtype`, both operands in `compute` (fp32: the rows as given and
    the values whole; a window's bfloat16, its weights' own dtype, which its rows are rounded to); its values
    made inside it and again inside its derivative (`held_values`). `frozen`, no gradient reaches the bank
    (an NVFP4 matrix's, a window's); else its values' reaches the planes they are made of (a ternary
    matrix's scale)."""
    from dew.nn.kernels import gemm

    def product(rows: jax.Array, made: jax.Array) -> jax.Array:
        summed = gemm.gemm(rows, jax.lax.stop_gradient(made) if frozen else made, group_sizes,
                           compute=compute, out_dtype=out_dtype, precision=precision, gather=gather,
                           interpret_on_cpu=interpret_on_cpu)
        assert isinstance(summed, jax.Array), "an unpaired product has one output"
        return summed

    return held_values(product, rows, bank, decoded_values)
