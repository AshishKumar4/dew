"""A frozen bfloat16 matrix's lossless 13-bit window's product (`window_product`, row 5387): its words read
where they lie by Rime's GEMM (`formats.Bf16Window`: its byte and nibble planes each depth's lanes, its meta's
base and escapes its sides, `window_bits` the one decode), each weight its stored bfloat16 bits again, where
Rime takes the call; else the decoded matrix's XLA dot."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike

from dew._rime.composites.gemm import packing
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import gemm, gemm_words, xla_products
from dew.nn.kernels._gemm.declared import declared_product
from dew.nn.kernels.axes import GROUPS, depth_blocks
from dew.nn.kernels.formats import WINDOW as LAYOUT, Bf16Window, window_bits
from dew.nn.kernels.product import declared, packed_declared
from dew.nn.precision import stated_algorithm
from dew.nn.sharding import launched_whole

WINDOW_ROW = "ledger 5387"

WINDOW_PACKING = packing(LAYOUT.group, LAYOUT.words, (8, LAYOUT.block_words, 0),
                         (4, LAYOUT.block_words, LAYOUT.byte_words))
"""How a window's words lie as Rime's GEMM reads them: a group's bytes (sign and mantissa, or an escape's
index) in `byte_blocks` blocks of `block_words` words, then its 4-bit offsets in one block of them
(`WindowLayout.byte_depth`, `nibble_depth`)."""


def _window_sides(meta: jax.Array) -> tuple[jax.Array, ...]:
    """A window's meta words as its read's sides (`[..., width, depth / group]` uint32 each): its groups'
    base, then its two escape words (`WindowLayout.base_word`, `escape_words`)."""
    meta = jnp.asarray(meta, jnp.uint32)
    return tuple(meta[..., word::LAYOUT.meta_words] for word in (LAYOUT.base_word, *LAYOUT.escape_words))


@functools.cache
def _window_read(*, grouped: bool) -> str:
    """The program Rime's GEMM reads a window's words through (`WINDOW_PACKING`): each depth's byte and
    offset its lanes, its group's base and escape words its sides (`_window_sides`, a bank's by its group),
    its weight's bfloat16 bits by `window_bits` read as its value, exact."""
    from dew._rime import hooks as rime_hooks

    def read(byte, offset, base, low, high):
        held = window_bits(byte, offset, base, (low, high))
        return jax.lax.bitcast_convert_type((held & 0xFFFF) << 16, jnp.float32)

    axes = (*((GROUPS,) if grouped else ()), 'rows', depth_blocks(LAYOUT.group))
    tile = jax.ShapeDtypeStruct((rime_hooks.TILE[0], 1), jnp.uint32)
    return rime_hooks.program(read, 2, [(tile, axes)] * 3, ('rows', 'depth'), jnp.float32, (jnp.bfloat16,),
                              unsigned=(0, 1)).text


WINDOW_READ = gemm_words.RimeRead(WINDOW_PACKING, _window_read, _window_sides)
"""How Rime's GEMM reads a window where it lies."""

WINDOW = gemm_words.word_packed_op("the decoded matrix's XLA product", WINDOW_ROW)
"""The window product's selector: Rime's read of it where it takes the call, else the decoded matrix's XLA
dot."""


def window_takes(compute, precision: PrecisionLike, out_dtype) -> bool:
    """Whether a window's product (`window_product`) is the one a call asks of rows multiplied in `compute`
    under `precision` into `out_dtype`: its rows bfloat16, as it rounds them, and either its own arithmetic
    (each product exact, fp32 sums none promoted, an algorithm stated by neither the call nor the run, whose
    dot is the run's: `product.declared`) or one the call declares that its own is not
    (`product.packed_declared`), which its selector resolves before any decode, a launch named for it refusing
    it and its values' product taking it (row 21625). Elsewhere (rows of another dtype, an fp32 output's
    promoted sums, a precision level stated over a run's algorithm) the call's matrix is its decoded one, as
    `gemm` and a `Dense` multiply it."""
    if jnp.dtype(compute) != jnp.dtype(jnp.bfloat16):
        return False
    if packed_declared(precision, out_dtype) is not None:
        return True
    return not declared(compute, precision, outputs=(out_dtype,)).promoted and stated_algorithm(None) is None


@jax.checkpoint
def _decoded_dot(rows: jax.Array, window: Bf16Window, group_sizes: jax.Array | None) -> jax.Array:
    """The window's decoded matrix's XLA dot (`xla_products.decoded_dot`), decoded here and again in its
    derivative (`jax.checkpoint`): what the derivative holds is the window, packed, which a scan over layers
    forwards, where it stacked each step's decoded copy in bfloat16 (row 14220)."""
    return xla_products.decoded_dot(rows, gemm.decoded_matrix(window, rows), group_sizes)


def window_product(lhs: jax.Array, window: Bf16Window, group_sizes: jax.Array | None = None, *,
                   out_dtype=None, precision: PrecisionLike = None, interpret_on_cpu: bool = False
                   ) -> jax.Array:
    """`lhs @ window` for a lossless bfloat16 window (`formats.Bf16Window`, row 5387: `[depth, width]`
    dense, or `[groups, depth, width]` grouped by `group_sizes`): `lhs` rounded to bfloat16, each product of
    a decoded weight (its stored bits again) exact, summed in fp32 and rounded once to `out_dtype` (`lhs`'s
    where None); read where it lies by Rime's GEMM where the selector takes it (`WINDOW`), else the
    decoded matrix's XLA dot (`xla_products.decoded_dot`). Frozen: its gradient is the rows' alone. A
    `precision` declaring another arithmetic (a dot algorithm stated, `product.packed_declared`) is the
    ordinary product under it of the rows rounded alike and the decoded weights, both bfloat16, as a layer
    over its kernel multiplies them, decoded inside it and its derivative (`declared.declared_product`, row
    21626), which Rime's read, named for it, refuses."""
    out_dtype = lhs.dtype if out_dtype is None else out_dtype
    said = packed_declared(precision, out_dtype)
    rows = lhs.astype(jnp.bfloat16)
    meta = jnp.asarray(window.meta)
    dense, words, sizes, bank, rime = gemm_words.word_packed(
        WINDOW, WINDOW_READ, window, lhs, group_sizes, meta,
        lambda words, sizes: launched_whole(lhs, window, group_sizes), name="window_product",
        interpret_on_cpu=interpret_on_cpu, declared=said)
    if said is not None:
        return declared_product(rows, window.admitted(), None if dense else sizes, out_dtype=out_dtype,
                                precision=precision, compute=jnp.bfloat16, interpret_on_cpu=interpret_on_cpu)
    if rime:
        value, pulled, portable = gemm_words.word_packed_rules(WINDOW_READ, bank, interpret_on_cpu,
                                                               dense=dense)
        product = bind(Statement("test_a_window_product_holds_every_order", meaning=portable),
                       Realization(value, launch=True, pulled=pulled))
        operands = (words, sizes, meta)
    else:
        product = _decoded_dot
        operands = (window, None if dense else sizes)
    summed = gemm._interpreted(product, interpret_on_cpu, rows, *operands)
    return summed.astype(out_dtype)
