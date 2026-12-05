"""How a product's declared precision reads (`precision_names`), and the one it multiplies at
(`effective_precision`): JAX's precision values alone, read as JAX reads them, so a price of a product's mode
(`templates.product_modes`) reads them without the precision seams (`dew.nn.precision`)."""
import jax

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


def asks_default_precision(precision: jax.lax.PrecisionLike, *, configured: bool = False) -> bool:
    """Whether `precision` asks for no more than the default. With
    `configured`, an unset precision reads `jax_default_matmul_precision`,
    the default a product without one gets."""
    return precision_names(effective_precision(precision) if configured else precision) <= {'DEFAULT'}


def effective_precision(precision: jax.lax.PrecisionLike) -> jax.lax.PrecisionLike:
    """The precision a product multiplies at, resolved once: the one it states, else the run's configured
    one (`jax_default_matmul_precision`, a run's `Numerics.matmul`, `generation.run_precision`), which a
    route takes as the call's declaration, honouring it or handing the call to a route that does, never
    replacing it with a backend's own arithmetic."""
    return precision if precision_names(precision) else _facts.configured("jax_default_matmul_precision")
