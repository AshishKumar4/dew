"""The low-precision products' test operands, one builder each: an NVFP4 matrix of random codes under
power-of-two block scales and its exact values (`nvfp4`), a normal draw whose blocks of the product's depth
span a range of binades (`spread`), as the MX and NVFP4 block-scaled products' tests and matrix cells draw
them, and a float format's values at every edge of its bits (`edge_values`), as a reading or a scaling of
them is tested; and the packed products' one harness: a product on a route a GPU takes (`routed`) against
its values' float64 product (`grouped_truth`)."""

import contextlib
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn import fake_quant
from dew.nn.kernels import formats, generation


def routed(product, *operands, cotangent=None, gpu: str | None = None, choice: str, kernel: str, **chosen):
    """`product(*operands)` on `gpu` (assumed; the device's own where None) with `choice` named `kernel` (and
    `chosen`'s other choices), and its first operand's gradient under `cotangent` where given (else None),
    as one compiled program: run op by op, an interpreted launch's derivative compiled its every operation
    apart. The route `choice` reported is `kernel`'s."""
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
    """An NVFP4 matrix (`formats.NvFp4.of`) of random E2M1 codes (`fake_quant.E2M1`, each code's value) under
    power-of-two block scales from 2^-3 to 2^3 and the tensor's `scale`, and its values in float64, each
    exact: code times block scale times `scale`."""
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


def edge_values(dtype) -> np.ndarray:
    """A float format's values across every binade, of both signs, from their bits: zeros, subnormals of
    every leading bit's place and the least and largest, the least normal and the largest, normals across
    every exponent, and significands of ties to even at every shift (1.5, 3 and an ulp, a subnormal's 0b11
    and 0b101 leads): every edge of a reading or a scaling of its bits."""
    limits = jnp.finfo(dtype)
    word = np.dtype(f"uint{limits.bits}")
    width = limits.nmant
    infinite = int(np.asarray(np.inf, dtype).view(word)[()])
    one, three = (int(np.asarray(value, dtype).view(word)[()]) for value in (1.5, 3.0))
    bits = np.concatenate([
        np.arange(0, 1 << width, ((1 << width) // 2047) | 1, dtype=word),
        np.arange(1 << width, infinite, ((infinite - (1 << width)) // 2047) | 1, dtype=word),
        # A subnormal led by each bit's place, its lower bits mixed: every leading-bit position.
        np.asarray([(1 << place) | ((1 << place) - 1) // 3 for place in range(width)], word),
        np.asarray([0, 1, 2, 3, (1 << width) - 1, 1 << width, infinite - 1, 3 << (width - 1),
                    *([5 << (width - 3)] if width >= 3 else []), one, three + 1], word)])
    values = bits.view(dtype)
    return np.concatenate([values, -values])


class StageRef:
    """Mutable host-backed Pallas ref stub for bitwise stage-decode tests (`packed.stage_decoded_words`)."""

    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def __getitem__(self, key):
        return jnp.asarray(self.arr) if key is Ellipsis else jnp.asarray(self.arr[key])

    def __setitem__(self, key, val):
        rows, sl = key
        self.arr[rows, sl.start:sl.start + sl.size] = np.asarray(val)


def decoded_weight_dot(x, weights, *, dtype=jnp.float32):
    """Plain reference dot against a decoded packed weight bank (`TernaryWeights`)."""
    w_dec = (weights.decoded(jnp.float64) if dtype == jnp.float64
             else weights.decoded(jnp.bfloat16).astype(dtype))
    return jax.lax.dot(x.astype(dtype), w_dec, preferred_element_type=dtype)
