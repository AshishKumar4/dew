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


def _lower_for_target(fn, target: str) -> None:
    """Lower a 2-vector Mosaic GPU warpgroup scan kernel for `target` on any host."""
    vector = jax.ShapeDtypeStruct((POSITIONS[-1],), jnp.float32)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), target)
    with generation.assumed(target), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(fn).trace(vector, vector).lower(lowering_platforms=("cuda",))


@pytest.mark.parametrize("target", ["sm80", "sm90"])
@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_the_scan_lowers_for_each_family(target, reverse, exclusive):
    """The scan's Mosaic GPU form lowers for an A100 and an H100 on any host, as the GPU gate runs it."""
    _lower_for_target(functools.partial(_scanned, reverse=reverse, exclusive=exclusive, interpret=None),
                      target)


def _log_scanned(log_decays, writes, carried: float, *, exclusive: bool = False, interpret):
    """`scan.log_linear_scan`'s states and final state over `log_decays` and `writes` `[T]` from `carried`."""
    positions = log_decays.shape[0]

    def body(g_gmem, b_gmem, states_gmem, last_gmem, exchanged):
        layout = scan.blocked(positions)
        g, b = (plgpu.load(gmem, layout=layout, optimized=False) for gmem in (g_gmem, b_gmem))
        states, last = scan.log_linear_scan(g, b, jnp.asarray(carried, jnp.float32), exchanged,
                                            exclusive=exclusive, interpret=interpret is not None)
        plgpu.store(states_gmem, states, optimized=False)
        last_gmem[0] = last

    vector, scalar = (jax.ShapeDtypeStruct(shape, jnp.float32) for shape in ((positions,), (1,)))
    return plgpu.kernel(body, out_type=(vector, scalar), grid=(1,), grid_names=("block",),
                        scratch_types=(scan.log_scratch(),), compiler_params=mosaic.compiler_params(),
                        interpret=interpret)(log_decays, writes)


@pytest.mark.parametrize("target", ["sm80", "sm90"])
@pytest.mark.parametrize("exclusive", [False, True])
def test_log_linear_scan_lowers_for_each_family(target, exclusive):
    """`scan.log_linear_scan` lowers inclusive and exclusive forms for an A100 and an H100 (row 7878)."""
    _lower_for_target(functools.partial(_log_scanned, carried=CARRIED, exclusive=exclusive, interpret=None),
                      target)


@pytest.mark.parametrize("exclusive", [False, True])
def test_log_linear_scan_preserves_deep_decay_and_cancellation(exclusive):
    """`scan.log_linear_scan` keeps a carried state `2^120` decaying by `exp(-128)` (multi-token and
    single-token without premature reset), cancels opposing buckets before absorbing later writes, handles
    hard resets, and keeps write-only prefixes cancelling against `carried = -2^127` finite (row 7878)."""
    positions = scan.THREADS
    log_decays = np.zeros((positions,), np.float32)
    log_decays[:32] = -4.0
    writes = np.zeros((positions,), np.float32)
    carried = float(np.float32(2.0 ** 120))
    states, last = _log_scanned(log_decays, writes, carried, exclusive=exclusive,
                                interpret=plgpu.InterpretGPUParams())
    inclusive = np.array([carried * np.exp(-4.0 * min(t + 1, 32)) for t in range(positions)], np.float64)
    truth = np.concatenate([[carried], inclusive[:-1]]) if exclusive else inclusive
    assert_fp32_reduction_bound(np.asarray(states, np.float64), truth, np.abs(truth), positions)
    assert_fp32_reduction_bound(np.asarray(last, np.float64), [inclusive[-1]], [np.abs(inclusive[-1])],
                                positions)
    assert np.asarray(states)[31] != 0.0 and np.asarray(last)[0] != 0.0

    # Single-token log_d = -128 (where exp(-128) underflows to 0 in fp32) at token 0, across warps (64),
    # and inside a 2-item thread (token 1 of 2*THREADS) must survive without premature reset.
    for size, at in ((positions, 0), (positions, 64), (2 * positions, 1)):
        deep_g = np.zeros((size,), np.float32)
        deep_g[at] = -128.0
        deep_b = np.zeros((size,), np.float32)
        d_states, d_last = _log_scanned(deep_g, deep_b, carried, exclusive=exclusive,
                                        interpret=plgpu.InterpretGPUParams())
        decayed = np.float64(carried) * np.exp(np.float64(-128.0))
        d_inc = np.where(np.arange(size) >= at, decayed, np.float64(carried))
        d_truth = np.concatenate([[carried], d_inc[:-1]]) if exclusive else d_inc
        assert_fp32_reduction_bound(np.asarray(d_states, np.float64), d_truth, np.abs(d_truth), size)
        assert_fp32_reduction_bound(np.asarray(d_last, np.float64), [decayed], [abs(decayed)], size)
        assert np.all(np.asarray(d_states)[at + int(exclusive):] != 0.0) and np.asarray(d_last)[0] != 0.0

    # In-thread write of 2^120 at token 0 followed by single-token log_d = -128 at token 1 (same thread).
    pair_g = np.zeros((2 * positions,), np.float32)
    pair_g[1] = -128.0
    pair_b = np.zeros((2 * positions,), np.float32)
    pair_b[0] = carried
    p_states, p_last = _log_scanned(pair_g, pair_b, 0.0, exclusive=exclusive,
                                    interpret=plgpu.InterpretGPUParams())
    decayed = np.float64(carried) * np.exp(np.float64(-128.0))
    p_inc = np.full((2 * positions,), decayed, np.float64)
    p_inc[0] = np.float64(carried)
    p_truth = np.concatenate([[0.0], p_inc[:-1]]) if exclusive else p_inc
    assert_fp32_reduction_bound(np.asarray(p_states, np.float64), p_truth, np.abs(p_truth), 2 * positions)
    assert_fp32_reduction_bound(np.asarray(p_last, np.float64), [decayed], [abs(decayed)], 2 * positions)
    assert np.asarray(p_last)[0] != 0.0

    # Opposing buckets in a 4-item thread: carry 2^111 with [-2^110, -2^110, 1, 0] in the last thread must
    # cancel to 0 before adding 1 (exact [2^110, 0, 1, 1] and final carry 1).
    bucket_g = np.zeros((4 * positions,), np.float32)
    bucket_b = np.zeros((4 * positions,), np.float32)
    half = np.float32(2.0 ** 110)
    bucket_b[-4:] = np.array([-half, -half, 1.0, 0.0], np.float32)
    b_states, b_last = _log_scanned(bucket_g, bucket_b, float(np.float32(2.0 ** 111)), exclusive=exclusive,
                                    interpret=plgpu.InterpretGPUParams())
    tail = np.array([2.0 ** 111, half, 0.0, 1.0], np.float32) if exclusive else np.array(
        [half, 0.0, 1.0, 1.0], np.float32)
    np.testing.assert_array_equal(np.asarray(b_states)[-4:], tail)
    np.testing.assert_array_equal(np.asarray(b_last), np.float32(1.0))

    # Reset at position 64 clears carried state even when it was 2^120.
    reset_g = log_decays.copy()
    reset_g[64] = -1e9
    reset_b = np.zeros((positions,), np.float32)
    reset_b[64] = 3.5
    r_states, r_last = _log_scanned(reset_g, reset_b, carried, exclusive=exclusive,
                                    interpret=plgpu.InterpretGPUParams())
    np.testing.assert_array_equal(np.asarray(r_states)[65 if exclusive else 64:], np.float32(3.5))
    np.testing.assert_array_equal(np.asarray(r_last), np.float32(3.5))

    # Write-only prefix [2^127, 2^127, 0, ...] with zero decay and carried = -2^127 stays finite.
    big = np.float32(2.0 ** 127)
    cancel_g = np.zeros((positions,), np.float32)
    cancel_b = np.zeros((positions,), np.float32)
    cancel_b[:2] = big
    c_states, c_last = _log_scanned(cancel_g, cancel_b, float(-big), exclusive=exclusive,
                                    interpret=plgpu.InterpretGPUParams())
    expected = np.full((positions,), big, np.float32)
    expected[0] = np.float32(0.0)
    if exclusive:
        expected = np.concatenate([np.array([-big], np.float32), expected[:-1]])
    np.testing.assert_array_equal(np.asarray(c_states), expected)
    np.testing.assert_array_equal(np.asarray(c_last), big)


def the_scan_walks_the_recurrence_on_this_gpu(positions: int, reverse: bool, exclusive: bool) -> None:
    """The scan compiled and run on this GPU: its shuffles and its warps' exchange as the hardware runs
    them, its program compiled in a tier's prepare (`ahead_arm`)."""
    from reference_error import ahead_arm

    decays, writes = _recurrence(positions, seed=1)
    scanned = functools.partial(_scanned, reverse=reverse, exclusive=exclusive, interpret=None)
    label = f"the warpgroup scan: {positions}{' reversed' * reverse}{' exclusive' * exclusive}"
    _assert_walked(ahead_arm(jax.jit(scanned), label)(decays, writes), decays, writes, reverse, exclusive)
