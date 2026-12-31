"""Typed KV-cache quantization formats (`int8` Hadamard per-token/head, `float8_e4m3fn` per-token/head,
and OCP block-32 E8M0 `mxfp8`): one source of truth for storage dtypes, scale shapes, rotations, encoding,
and decoding shared across writer, sparse reader, prefix store, paged decode, and checkpoint restore
(row 19379)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.fake_quant import E4M3_MAX
from dew.nn.kernels.generation import backend
from dew.nn.kernels.product import MXFP8
from dew.nn.precision import correctly_rounded_divide, exact_float32, float32_einsum, widened

KVDtype = Literal["int8", "float8_e4m3fn", "mxfp8"]
"""The storage formats a quantized KV cache takes."""

_SCALAR_LIMITS = {"int8": 127.0, "float8_e4m3fn": E4M3_MAX}


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ScalePair:
    """Paired key/value scale buffers for a quantized paged KV pool (`kv_cache.KVStore.decode`,
    Rime's decode dequantizing in its walk: `composites.DecodeCache`)."""

    keys: jax.Array
    values: jax.Array


def validate_hadamard(size: int) -> None:
    """Validate that `size` is a power-of-two head width for Hadamard key rotation without allocating."""
    if size < 1 or size & (size - 1):
        raise ValueError(f"an int8 KV cache rotates keys by a Hadamard matrix, which needs a "
                         f"power-of-two head_dim; got {size}. quantized='float8_e4m3fn' takes any width")


@dataclasses.dataclass(frozen=True)
class KVFormat:
    """One quantized KV-cache storage format: code dtype, scale dtype, optional channel block size (`None`
    for one fp32 scale per token and head; `32` for OCP block-32 E8M0 MXFP8), and whether stored keys are
    Hadamard-rotated."""

    name: KVDtype
    code_dtype: jnp.dtype
    scale_dtype: jnp.dtype
    block_size: int | None
    rotated: bool

    def validate_width(self, head_dim: int, *, key: bool = True) -> None:
        """Raise `ValueError` when `head_dim` is incompatible with this format's key rotation or block
        size (without allocating)."""
        if self.rotated and key:
            validate_hadamard(head_dim)
        if self.block_size is not None and head_dim % self.block_size:
            raise ValueError(
                f"quantized={self.name!r} requires head_dim divisible by {self.block_size}, got {head_dim}")

    def scale_shape(self, code_shape: tuple[int, ...], *, paged: bool) -> tuple[int, ...]:
        """Scale leaf shape for codes of `code_shape`, head-major in both dense and paged layouts so
        sharding (`serving_kernel.SCALES`), `shard_specs`, writes, gathers, prefix stores, regrouping, and
        restore share one convention:
        - paged (`[heads, pages, page_size, dim]`): `[heads, pages, page_size]` (scalar) or
          `[heads, pages, page_size, dim // block_size]` (block-scaled);
        - dense (`[rows, capacity, heads, dim]`): `[rows, heads, capacity]` (scalar) or
          `[rows, heads, capacity, dim // block_size]` (block-scaled)."""
        trailing = () if self.block_size is None else (code_shape[-1] // self.block_size,)
        if paged:
            return (*code_shape[:-1], *trailing)
        rows, capacity, heads, _ = code_shape
        return (rows, heads, capacity, *trailing)

    def encode(self, values: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Quantize `values` `[..., head_dim]` into `(codes, scales)` in this format's dtypes."""
        if self.block_size is not None:
            from dew.nn.kernels.formats import MxFp8

            mx = MxFp8.quantized(values, transpose=False, tiled=False)
            return mx.codes, mx.scales
        return _quantize_scalar(values, self.name)

    def decode(self, codes: jax.Array, scales: jax.Array, dtype: jnp.dtype) -> jax.Array:
        """Dequantize `codes` and `scales` back into `dtype`."""
        if self.block_size is not None:
            from dew.nn.kernels.formats import MxFp8

            return MxFp8(codes, scales).decoded(dtype)
        wide = jnp.promote_types(dtype, jnp.float32)
        return (codes.astype(wide) * scales[..., None].astype(wide)).astype(dtype)


FORMATS: Mapping[KVDtype, KVFormat] = {
    "int8": KVFormat("int8", jnp.dtype(jnp.int8), jnp.dtype(jnp.float32), block_size=None, rotated=True),
    "float8_e4m3fn": KVFormat("float8_e4m3fn", jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float32),
                              block_size=None, rotated=False),
    "mxfp8": KVFormat("mxfp8", jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(MXFP8.scale),
                      block_size=MXFP8.depth, rotated=False),
}


def format_of(kind: KVDtype) -> KVFormat:
    """Return the `KVFormat` descriptor for `kind`, raising `ValueError` for unknown names."""
    fmt = FORMATS.get(kind)
    if fmt is None:
        raise ValueError(f"quantized is one of {sorted(FORMATS)} or None, got {kind!r}")
    return fmt


def _quantize_scalar(values: jax.Array, dtype: KVDtype) -> tuple[jax.Array, jax.Array]:
    """Per-token/head quantization into `int8` or `float8_e4m3fn` with one fp32 scale per vector."""
    wide = widened(values)
    amax = jnp.max(jnp.abs(wide), axis=-1)
    scaled_amax = correctly_rounded_divide(
        amax, jnp.asarray(_SCALAR_LIMITS[dtype], amax.dtype)).astype(jnp.float32)
    scale = jnp.where(scaled_amax >= jnp.finfo(jnp.float32).tiny, scaled_amax, 1.0)
    inverse = correctly_rounded_divide(jnp.ones((), wide.dtype), scale.astype(wide.dtype))
    scaled = (wide * inverse[..., None]).astype(jnp.float32)
    if dtype == "int8":
        return jnp.clip(jnp.rint(scaled), -127, 127).astype(jnp.int8), scale
    return scaled.astype(jnp.dtype(dtype)), scale


def quantize(values: jax.Array, dtype: KVDtype) -> tuple[jax.Array, jax.Array]:
    """`values` `[..., head_dim]` quantized in `dtype` (`int8`, `float8_e4m3fn`, or block-32 E8M0 `mxfp8`),
    returning `(codes, scales)`."""
    return format_of(dtype).encode(values)


def dequantize(stored: jax.Array, scale: jax.Array, dtype: jnp.dtype,
               fmt: KVDtype | None = None) -> jax.Array:
    """`stored` codes dequantized by `scale` into `dtype` (`mxfp8` inferred from E8M0 `scale` when `fmt` is
    omitted, preserving exact float32/float64 behavior for per-head scales)."""
    if fmt is not None:
        return format_of(fmt).decode(stored, scale, dtype)
    if jnp.dtype(scale.dtype) == FORMATS["mxfp8"].scale_dtype:
        return FORMATS["mxfp8"].decode(stored, scale, dtype)
    wide = jnp.promote_types(dtype, jnp.float32)
    return (stored.astype(wide) * scale[..., None].astype(wide)).astype(dtype)


def hadamard(size: int) -> jax.Array:
    """Sylvester's Hadamard matrix of order `size`, scaled to be orthonormal and symmetric: a float32
    constant formed on the host, each entry ±1 over float32's sqrt(size), as XLA's float32 quotient is."""
    import scipy.linalg

    validate_hadamard(size)
    return jnp.asarray(scipy.linalg.hadamard(size).astype(np.float32) / np.float32(math.sqrt(size)))


def rotated(values: jax.Array, rotation: jax.Array) -> jax.Array:
    """`values` `[..., head_dim]` times the rotation, computed in float32 (a float64 value's in float64), in
    `values`' dtype."""
    product = float32_einsum("...d,de->...e", widened(values),
                             rotation, precision=exact_float32(None))
    return product.astype(values.dtype)


def as_words(x: jax.Array) -> jax.Array:
    """`x`'s bits with its last axis packed into uint32 words, for a scatter
    to move on a GPU.

    XLA's scatter stores one element a thread, so bf16 caches moved two bytes
    a store: Qwen3-0.6B's 8-prompt admission write took 0.63 against 0.28 ms
    as words over 16 caches on an RTX 4080, the same bits (docs/performance.md).
    `x` itself where its elements are bool or a word wide already, its last
    axis does not fill whole words, or the backend is not a GPU, where a TPU
    tiles two-byte arrays on another axis.
    """
    per_word = 4 // x.dtype.itemsize
    if backend() != 'gpu' or x.dtype == jnp.bool_ or per_word < 2 or x.shape[-1] % per_word:
        return x
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // per_word, per_word)
    return jax.lax.bitcast_convert_type(pairs, jnp.uint32)


def from_words(words: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """The `dtype` elements `as_words` packed into `words`."""
    if words.dtype == jnp.dtype(dtype):
        return words
    unpacked = jax.lax.bitcast_convert_type(words, dtype)
    # The last axis named, not inferred, so a leaf with no elements (a one-tap conv's history) keeps it.
    return unpacked.reshape(*words.shape[:-1], words.shape[-1] * unpacked.shape[-1])
