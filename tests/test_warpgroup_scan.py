"""The toolkit's warpgroup scan (dew.nn.kernels.templates.scan) of a first-order linear recurrence over a
block of positions: forward and reverse, from a carried state, against the recurrence walked in float64.
Interpreted, the scan is XLA's; its Mosaic GPU form lowers for an A100 and an H100 here and runs on one in
the GPU gate (test_gpu_gemm)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.sharding import Mesh
from reference_error import assert_fp32_reduction_bound

from dew.nn.kernels import generation
from dew.nn.kernels.templates import mosaic, scan

pytestmark = pytest.mark.kernel

POSITIONS = (1024, 2048)
"""A block of 8 positions a thread and one of 16, mamba_ssm's selective scan backward's (kNItems)."""

CARRIED = 0.75


def _scanned(decays, writes, *, reverse: bool, exclusive: bool = False, interpret):
    """`scan.linear_scan`'s states of `decays` and `writes` `[T]` from `CARRIED`, the state past them, and
    `scan.summed`'s sum of the writes, in one warpgroup's kernel, its operands read from and its results
    written to global memory directly."""
    positions = decays.shape[0]

    def body(a_gmem, b_gmem, states_gmem, last_gmem, total_gmem, exchanged):
        layout = scan.blocked(positions)
        a, b = (plgpu.load(gmem, layout=layout, optimized=False) for gmem in (a_gmem, b_gmem))
        interpreted = interpret is not None
        states, last = scan.linear_scan(a, b, jnp.asarray(CARRIED, jnp.float32), exchanged,
                                        reverse=reverse, exclusive=exclusive, interpret=interpreted)
        plgpu.store(states_gmem, states, optimized=False)
        last_gmem[0] = last
        total_gmem[0] = scan.summed(b, exchanged, interpret=interpreted)

    vector, scalar = (jax.ShapeDtypeStruct(shape, jnp.float32) for shape in ((positions,), (1,)))
    return plgpu.kernel(body, out_type=(vector, scalar, scalar), grid=(1,), grid_names=("block",),
                        scratch_types=(scan.scratch(),), compiler_params=mosaic.compiler_params(),
                        interpret=interpret)(decays, writes)


def _recurrence(positions: int, seed: int = 0):
    """Decays in (0.9, 1) and writes of either sign: a state that grows over the block, as a decay near
    one carries it."""
    rng = np.random.default_rng(seed)
    # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device.
    decays = rng.uniform(0.9, 1.0, (positions,)).astype(np.float32)
    writes = rng.normal(size=(positions,)).astype(np.float32)
    return decays, writes


def _walked(decays, writes, reverse: bool, exclusive: bool) -> tuple[np.ndarray, float]:
    """The recurrence walked position by position in float64: each position's state (the one before it in
    the walk's order where `exclusive`) and the state past the block."""
    a, b = (np.asarray(x, np.float64) for x in (decays, writes))
    order = range(len(a) - 1, -1, -1) if reverse else range(len(a))
    states, h = np.empty_like(a), CARRIED
    for t in order:
        before, h = h, a[t] * h + b[t]
        states[t] = before if exclusive else h
    return states, h


def _assert_walked(found, decays, writes, reverse: bool, exclusive: bool) -> None:
    """The kernel's states, last state and sum within an fp32 reduction's bound of the walk's
    (`assert_fp32_reduction_bound`): a state sums at most `T` products of writes and decays below one, so
    the largest state's size bounds each one's terms, and the sum's terms are the writes'."""
    states, last, total = (np.asarray(x, np.float64) for x in found)
    truth, past = _walked(decays, writes, reverse, exclusive)
    size = max(np.abs(truth).max(), abs(past))
    positions = len(truth)
    assert_fp32_reduction_bound(states, truth, np.full_like(truth, size), positions)
    assert_fp32_reduction_bound(last, [past], [size], positions)
    b = np.asarray(writes, np.float64)
    assert_fp32_reduction_bound(total, [b.sum()], [np.abs(b).sum()], positions)


@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("positions", POSITIONS)
def test_the_interpreted_scan_walks_the_recurrence(positions, reverse, exclusive):
    """Interpreted, the scan's states are the recurrence's from the carried state, forward and reverse,
    each position's own or the one before it, and the sum the writes'."""
    decays, writes = _recurrence(positions)
    found = _scanned(decays, writes, reverse=reverse, exclusive=exclusive,
                     interpret=plgpu.InterpretGPUParams())
    _assert_walked(found, decays, writes, reverse, exclusive)


def test_the_interpreted_sum_adds_in_the_kernels_order():
    """Interpreted, the sum adds as the kernel reduces (`scan._tree_summed`, Mosaic GPU's reduce): a warp's
    lanes with their neighbours first, so one position a thread with lanes 0, 1 and 16 holding 2^24, 1 and
    -2^24 sums to 0, the 1 lost to 2^24 before -2^24 joins; summed by halves (lane 0 with lane 16 first), or
    in order, it was 1 (the pin's confirm review, round 2)."""
    writes = np.zeros(scan.THREADS, np.float32)
    writes[[0, 1, 16]] = 2.0 ** 24, 1.0, -2.0 ** 24
    decays = np.full(scan.THREADS, 0.5, np.float32)
    _, _, total = _scanned(decays, writes, reverse=False, interpret=plgpu.InterpretGPUParams())
    assert float(np.asarray(total)[0]) == 0.0


@pytest.mark.parametrize("target", ["sm80", "sm90"])
@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_the_scan_lowers_for_each_family(target, reverse, exclusive):
    """The scan's Mosaic GPU form lowers for an A100 and an H100 on any host, as the GPU gate runs it."""
    vector = jax.ShapeDtypeStruct((POSITIONS[-1],), jnp.float32)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), target)
    scanned = functools.partial(_scanned, reverse=reverse, exclusive=exclusive, interpret=None)
    with generation.assumed(target), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(scanned).trace(vector, vector).lower(lowering_platforms=("cuda",))


def the_scan_walks_the_recurrence_on_this_gpu(positions: int, reverse: bool, exclusive: bool) -> None:
    """The scan compiled and run on this GPU: its shuffles and its warps' exchange as the hardware runs
    them, its program compiled in a tier's prepare (`ahead_arm`)."""
    from reference_error import ahead_arm

    decays, writes = _recurrence(positions, seed=1)
    scanned = functools.partial(_scanned, reverse=reverse, exclusive=exclusive, interpret=None)
    label = f"the warpgroup scan: {positions}{' reversed' * reverse}{' exclusive' * exclusive}"
    _assert_walked(ahead_arm(jax.jit(scanned), label)(decays, writes), decays, writes, reverse, exclusive)
