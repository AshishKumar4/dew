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


def edge_values(dtype) -> np.ndarray:
    """A float format's values of both signs from their bits, every edge of reading or scaling them:
    binades, subnormal leads, extremes, and ties to even at every shift (1.5, 3 + an ulp, 0b11, 0b101)."""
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


def split_and_alone(pulled, rows, matrices, cotangent, sizes, *, devices: int = 8) -> tuple[list, list]:
    """`pulled(rows, matrices, cotangent, sizes)` (a recipe's grouped call and its pullback) with `rows` and
    `cotangent` split by their rows over an Explicit data axis of `devices`, the `sizes` counting every
    device's rows, and each device's share run alone, its sizes its share of each group: the split run's
    leaves and each device's, as arrays."""
    from dew.distributed.placement import MeshSpec

    ends, starts = np.cumsum(sizes), np.cumsum(sizes) - sizes
    share, alone = rows.shape[0] // devices, []
    for device in range(devices):
        lo, hi = device * share, (device + 1) * share
        local = np.clip(ends, lo, hi) - np.clip(starts, lo, hi)
        alone.append([np.asarray(leaf) for leaf in jax.jit(pulled)(
            rows[lo:hi], matrices, cotangent[lo:hi], jnp.asarray(local, jnp.int32))])
    mesh = MeshSpec(explicit=("data",)).build(jax.devices()[:devices])
    with jax.set_mesh(mesh):
        split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None))
        leaves = jax.jit(pulled)(jax.device_put(rows, split), matrices, jax.device_put(cotangent, split),
                                 jnp.asarray(sizes, jnp.int32))
    return [np.asarray(leaf) for leaf in leaves], alone
