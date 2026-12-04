"""Two mma.sync consumers' collective cp.async walk prefetching each step's first fragments (row 12695)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from generation_support import INTERPRETS
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.sharding import Mesh

from dew.nn.kernels import generation
from dew.nn.kernels.templates import bundles

INTERPRETED = plgpu.InterpretGPUParams()
ROWS, WIDTH, STEPS, CONSUMERS = 64, 64, 4, 2


def _prefetched_walk(x, segments: tuple[tuple[int, int], ...], interpret=INTERPRETED, bounds=jnp.int32):
    """Two consumers sharing one cp.async pipeline walk `segments` of `x`'s `ROWS`-row steps, stated common,
    their bounds traced: each step adds its tile to an fp32 sum, its first row read ahead by the pipeline's
    prefetch; compiled (not `interpret`), its tile's square through the family's fragments
    (`Family.products_across`, `first_fragments`: mma.sync, which the interpreter runs none of). Returns
    each consumer's sum and the prefetches each ran (`[CONSUMERS]`, counted in global memory as they run).
    Its segments' bounds are `bounds` (an int64 segment's under x64)."""
    family = bundles.named("mma.sync", jnp.bfloat16, None)

    def body(x_gmem, sums_gmem, counts_gmem):
        allocated = family.streams({'x': ((ROWS, WIDTH), jnp.bfloat16)}, 2, CONSUMERS)
        wg = jax.lax.axis_index("wg")
        counts_gmem[wg] = jnp.int32(0)

        def walked(*, streams):
            first = jnp.asarray(0, bounds)
            views = {'x': (x_gmem, lambda j: (j, 0))}
            feed = family.opened(streams, views)

            def prefetch(slots):
                counts_gmem[wg] = counts_gmem[wg] + 1
                if interpret is False:
                    return family.first_fragments(slots['x'], slots['x'])
                return slots['x'][0, :].astype(jnp.float32)

            def step(at, slots, carry, accumulators, *, prefetched, boundary):
                del at
                (acc,) = accumulators
                if interpret is False:
                    acc, following = family.products_across(acc, slots['x'], slots['x'], prefetched,
                                                            boundary)
                    return (carry, (acc,)), following
                tile = slots['x'][...].astype(jnp.float32)
                return (carry, (acc + tile,)), boundary()

            walk_segments = tuple((step, first + lo, first + hi) for lo, hi in segments)

            def walk(streams, lo, hi, start):
                del lo, hi, start
                return family.walk(streams, walk_segments, (), ((ROWS, WIDTH),), interpret,
                                   first=first, prefetch=prefetch)[1][0]

            streamed = (first, first + STEPS)
            return family.walk_own(feed, views, streamed, streamed, wg, walk, common=True)

        sums_gmem[wg] = family.scoped(walked, streams=allocated)

    sums = jax.ShapeDtypeStruct((CONSUMERS, ROWS, WIDTH), jnp.float32)
    counts = jax.ShapeDtypeStruct((CONSUMERS,), jnp.int32)
    return family.kernel(body, out_type=(sums, counts), grid=(1,), grid_names=("programs",),
                         consumers=CONSUMERS, interpret=interpret, name="prefetched")(x)


@INTERPRETS
def test_a_walk_of_int64_bounds_walks_as_one_of_int32():
    """Interpreted under x64: the same empty, one-step and three-step segments, their bounds int64, prefetch
    and sum as int32 ones do: the walk's prologue counts its trips in their own dtype."""
    x = jnp.asarray(np.arange(STEPS * ROWS * WIDTH).reshape(STEPS * ROWS, WIDTH) % 7, jnp.bfloat16)
    with jax.enable_x64(new_val=True):
        walked = _prefetched_walk(x, ((0, 0), (0, 1), (1, STEPS)), bounds=jnp.int64)
        sums, counts = jax.block_until_ready(walked)
    np.testing.assert_array_equal(np.asarray(counts), [1 + 3] * CONSUMERS)
    expected = np.asarray(x, np.float32).reshape(STEPS, ROWS, WIDTH).sum(axis=0)
    for summed in np.asarray(sums):
        np.testing.assert_array_equal(summed, expected)


@INTERPRETS
def test_a_traced_empty_common_segment_prefetches_nothing():
    """Interpreted: two consumers' common segments, their bounds traced, of no step, one step and three steps
    each prefetch once a step: the first step's as they start, each later one's at the step before's
    boundary, none past the last step (whose slot no copy fills), so the one-step and three-step segments
    prefetch 1 and 3 times; the empty one, its pipeline run over no step, none (Dew's fork at post131, row
    12695: it had prefetched its first slot, which no copy filled). Each consumer's sum is every walked
    step's tile, and no two consumers' copies or reads race (one consumer stores each slot, both meeting
    before they read it)."""
    from jax._src.pallas.mosaic_gpu.interpret import interpret_pallas_call as interpreter

    x = jnp.asarray(np.arange(STEPS * ROWS * WIDTH).reshape(STEPS * ROWS, WIDTH) % 7, jnp.bfloat16)
    # Raced copies are recorded, not raised (`on_race="warn"`), and read once the kernel has run.
    races = plgpu.InterpretGPUParams(detect_races=True, on_race="warn")
    sums, counts = jax.block_until_ready(_prefetched_walk(x, ((0, 0), (0, 1), (1, STEPS)), interpret=races))
    assert not interpreter.get_races().races_found
    np.testing.assert_array_equal(np.asarray(counts), [1 + 3] * CONSUMERS)
    expected = np.asarray(x, np.float32).reshape(STEPS, ROWS, WIDTH).sum(axis=0)
    for summed in np.asarray(sums):
        np.testing.assert_array_equal(summed, expected)


def test_a_prefetching_common_walk_lowers_for_an_a100():
    """The prefetching walk's mma.sync products and fragments, its traced segments' pipelines whatever their
    trips, lower for an A100 on any host."""
    x = jax.ShapeDtypeStruct((STEPS * ROWS, WIDTH), jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    walked = functools.partial(_prefetched_walk, segments=((0, 0), (0, 1), (1, STEPS)), interpret=False)
    with generation.assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(walked).trace(x).lower(lowering_platforms=("cuda",))


def _walk_of(consumers: int, rows: int, columns: int, depth: int, steps: int, interpret: bool):
    """An A100 walk of `consumers` over a ring of three slots and `steps` known trips (at two, a rotation
    of its ring a trip, `_Walk.rotates`, its last steps' fewer waits unrolled after it), each step adding its
    slots' `[rows, depth] @ [depth, columns]` product into a carried sum, which consumer 0 stores."""
    family = bundles.of("sm80", jnp.bfloat16)

    def body(x_gmem, w_gmem, out_gmem):
        tiles = {"x": ((rows, depth), jnp.bfloat16), "w": ((depth, columns), jnp.bfloat16)}
        allocated = family.streams(tiles, 3, consumers)

        def scope(*, streams):
            views = {"x": (x_gmem, lambda j: (0, j)), "w": (w_gmem, lambda j: (j, 0))}
            rings = family.opened(streams, views)

            def step(index, slots, carry, accumulators):
                del index
                return carry, (family.products(accumulators[0], slots["x"], slots["w"]),)

            def walked(wg):
                _, (summed,) = family.walk(rings, ((step, 0, steps),), None, ((rows, columns),),
                                           interpret=interpret)

                @pl.when(wg == 0)
                def _():
                    out_gmem[...] = summed

            family.scheduled(consumers, walked, lambda: family.stream(rings, views, 0, steps))

        family.scoped(scope, streams=allocated)

    return family.kernel(body, out_type=jax.ShapeDtypeStruct((rows, columns), jnp.float32), grid=(1,),
                         grid_names=("programs",), consumers=consumers, interpret=interpret, name="walk_of")


def test_an_amperes_walk_of_two_consumers_over_three_slots_takes_every_step():
    """An A100 walk of two consumers over three slots and ten known trips, interpreted: exactly the product
    over small integers, every step summed (1eaa345f04 dropped the drain's last steps: an A100's
    two-consumer GEMMs off check 1 by 0.035 to 0.158, GEMM-A4-time)."""
    rows, columns, depth, steps = 64, 64, 16, 10
    draw = np.random.default_rng(2152)
    x = jnp.asarray(draw.integers(-3, 4, (rows, depth * steps)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (depth * steps, columns)), jnp.bfloat16)
    with generation.assumed("sm80"):
        summed = jax.jit(_walk_of(2, rows, columns, depth, steps, interpret=True))(x, w)
    np.testing.assert_array_equal(np.asarray(summed), np.asarray(x, np.float32) @ np.asarray(w, np.float32))


def test_an_amperes_walk_of_two_consumers_lowers_its_narrow_copies():
    """The same walk lowered for an A100 on any host, its 16-deep rows' blocks staged at a 32-byte swizzle,
    so each consumer's 32-row share of a slot is 8 bytes a thread: copied through L1 (`.ca`), the only form
    cp.async takes for fewer than 16 bytes (`gathered._Tiled.copied`; an 8-byte `.cg` copy is not a valid
    cp.async); its 256 columns' 16-row blocks shared by columns, two 128-byte tiles each
    (`swizzling.copy_tiles`)."""
    rows, columns, depth, steps = 64, 256, 16, 10
    x = jax.ShapeDtypeStruct((rows, depth * steps), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((depth * steps, columns), jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    with generation.assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(_walk_of(2, rows, columns, depth, steps, interpret=False)).trace(x, w).lower(
            lowering_platforms=("cuda",))
