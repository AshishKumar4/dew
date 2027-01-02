"""The low-precision products' test operands, one builder each, and the packed products' one harness:
a product on a route a GPU takes against its values' float64 product."""

import contextlib
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn import fake_quant
from dew.nn.kernels import formats, generation


def routed(product, *operands, cotangent=None, gpu: str | None = None, choice: str, kernel: str, **chosen):
    """`product(*operands)` and its first operand's gradient under `cotangent` (else None), as one
    compiled program: op by op, an interpreted launch's derivative compiled its every operation apart."""
    def run(cotangent, rows, *rest):
        if cotangent is None:
            return product(rows, *rest), None
        out, pull = jax.vjp(lambda rows: product(rows, *rest), rows)
        return out, pull(cotangent)[0]

    assumed = contextlib.nullcontext() if gpu is None else generation.assumed(gpu)
    with assumed, generation.chosen(**{choice: kernel}, **chosen), generation.routes() as routes:
        found = jax.jit(run)(cotangent, *operands)
    assert {route.kernel for route in routes if route.choice == choice} == {kernel}, routes
    return found


def grouped_truth(rows, values: np.ndarray, sizes=None) -> np.ndarray:
    """`rows @ values` in float64: each group's leading rows (`sizes` counting them) by its matrix of
    `values`, rows past the groups zero; one matrix's product where `sizes` is None."""
    rows = np.asarray(rows, np.float64)
    if sizes is None:
        return rows @ values
    truth = np.zeros((rows.shape[0], values.shape[-1]))
    for group, (first, last) in enumerate(itertools.pairwise(np.cumsum([0, *sizes]))):
        truth[first:last] = rows[first:last] @ values[group]
    return truth


def nvfp4(seed: int, depth: int, width: int, *, scale: float) -> tuple[formats.NvFp4, np.ndarray]:
    """An NVFP4 matrix (`formats.NvFp4.of`) of random E2M1 codes and its values in float64, each exact."""
    rng = np.random.default_rng(seed)
    magnitudes = fake_quant.E2M1[rng.integers(0, 16, size=(depth, width))].astype(np.float64)
    block = np.exp2(rng.integers(-3, 4, size=(depth // 16, width)))
    matrix = formats.NvFp4.of(jnp.asarray(magnitudes, jnp.float32), jnp.asarray(block, jnp.float8_e4m3fn),
                              scale)
    return matrix, magnitudes * np.repeat(block, 16, axis=0) * scale


def spread(rng: np.random.Generator | int, shape: tuple[int, ...], block: int) -> jnp.ndarray:
    """A normal draw of `shape` in fp32 whose `block`-deep blocks along its last axis span magnitudes from
    2^-6 to 2^6, a block's scale each (`rng` a generator, or a seed)."""
    rng = np.random.default_rng(rng)
    binades = np.exp2(rng.integers(-6, 7, size=(*shape[:-1], shape[-1] // block, 1)))
    values = rng.normal(size=(*shape[:-1], shape[-1] // block, block)) * binades
    return jnp.asarray(values.reshape(shape), jnp.float32)


def decoded_weight_dot(x, weights, *, dtype=jnp.float32):
    """Plain reference dot against a decoded packed weight bank (`TernaryWeights`)."""
    w_dec = (weights.decoded(jnp.float64) if dtype == jnp.float64
             else weights.decoded(jnp.bfloat16).astype(dtype))
    return jax.lax.dot(x.astype(dtype), w_dec, preferred_element_type=dtype)
