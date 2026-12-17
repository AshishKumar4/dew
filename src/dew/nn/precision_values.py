"""How a product's declared precision reads (`precision_names`), and the one it multiplies at
(`effective_precision`): JAX's precision values alone, read as JAX reads them, so a price of a product's mode
(`templates.product_modes`) reads them without the precision seams (`dew.nn.precision`)."""
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from dew import _facts


def precision_names(precision: jax.lax.PrecisionLike) -> frozenset[str]:
    """The canonical names a `jax.lax.PrecisionLike` spells, unordered.

    JAX's alias is None, a string, a `jax.lax.Precision`, a dot algorithm
    preset or a dot algorithm, or a pair of precisions; flax's is the same
    without the algorithms. A string is read as JAX reads
    `jax_default_matmul_precision`: a dot algorithm preset's name is that
    preset ('F32_F32_F32'), any other goes through `jax.lax.Precision`, so
    'tensorfloat32' is 'HIGH' and 'bfloat16' is 'DEFAULT'; a preset keeps its
    own name, and a dot algorithm, which has none, is named by its fields.
    """
    if precision is None:
        return frozenset()
    written = (precision,) if isinstance(
        precision, str | jax.lax.Precision | jax.lax.DotAlgorithmPreset | jax.lax.DotAlgorithm) else precision
    return frozenset(_name(one) for one in written if one is not None)


def _name(precision: str | jax.lax.Precision | jax.lax.DotAlgorithmPreset | jax.lax.DotAlgorithm) -> str:
    """The name of one precision `precision_names` takes, a string read as JAX reads one."""
    if isinstance(precision, jax.lax.DotAlgorithm):
        return repr(precision)
    if not isinstance(precision, str):
        return precision.name
    if precision in jax.lax.DotAlgorithmPreset.__members__:
        return jax.lax.DotAlgorithmPreset[precision].name
    return jax.lax.Precision(precision).name


def asks_default_precision(precision: jax.lax.PrecisionLike, *, configured: bool = False,
                           dtype: DTypeLike | None = None) -> bool:
    """Whether `precision` asks for no more than the default. With
    `configured`, an unset precision reads `jax_default_matmul_precision`,
    the default a product without one gets. With a 16-bit float `dtype`, the
    operands of the product asked, 'tensorfloat32' (HIGH) asks no more either:
    a level states how an fp32 operand rounds, and HIGH's rounding (TF32 on a
    GPU, three bf16 passes on a TPU) holds a 16-bit operand whole, so its
    product is the default's; 'highest' is the one level a 16-bit product
    reads as an ask for fp32 (a vocabulary head's fp32 logits)."""
    names = precision_names(effective_precision(precision) if configured else precision)
    return names <= ({'DEFAULT', 'HIGH'} if dtype is not None and half(dtype) else {'DEFAULT'})


def half(dtype: DTypeLike) -> bool:
    """Whether `dtype` is a 16-bit float (bfloat16, float16), whose products the kernels multiply exactly
    into fp32."""
    dtype = jnp.dtype(dtype)
    return jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize == 2


def effective_precision(precision: jax.lax.PrecisionLike) -> jax.lax.PrecisionLike:
    """The precision a product multiplies at, resolved once: the one it states, else the run's configured
    one (`jax_default_matmul_precision`, a run's `Numerics.matmul`, `generation.run_precision`), which a
    route takes as the call's declaration, honouring it or handing the call to a route that does, never
    replacing it with a backend's own arithmetic."""
    return precision if precision_names(precision) else _facts.matmul_precision()


def dtype_lossless_in(src_dtype: DTypeLike, dst_dtype: DTypeLike) -> bool:
    """Whether every finite value (normal or subnormal) of `src_dtype` is exact in `dst_dtype`: the same
    dtype, or two floating dtypes whose `dst_dtype` has as many significand bits, as wide a normal exponent
    range, as small a least subnormal and finite extrema as wide; a complex `dst_dtype` where its component
    dtype holds a real `src_dtype`'s values or a complex one's components (float32 into complex64, its real
    part). Never an integer's (int32 to float32 rounds 2**24 + 1), nor a complex into a real dtype, and no
    promotion is asked (a float8 against float32 has none)."""
    src_dt, dst_dt = jnp.dtype(src_dtype), jnp.dtype(dst_dtype)
    if src_dt == dst_dt:
        return True
    if jnp.issubdtype(dst_dt, jnp.complexfloating):
        component = jnp.finfo(dst_dt).dtype
        return dtype_lossless_in(jnp.finfo(src_dt).dtype if jnp.issubdtype(src_dt, jnp.complexfloating)
                                 else src_dt, component)
    if not (jnp.issubdtype(src_dt, jnp.floating) and jnp.issubdtype(dst_dt, jnp.floating)):
        return False
    src, dst = jnp.finfo(src_dt), jnp.finfo(dst_dt)
    return (int(src.nmant) <= int(dst.nmant)
            and int(src.minexp) >= int(dst.minexp)
            and int(src.minexp) - int(src.nmant) >= int(dst.minexp) - int(dst.nmant)
            and int(src.maxexp) <= int(dst.maxexp)
            and float(src.min) >= float(dst.min) and float(src.max) <= float(dst.max))
