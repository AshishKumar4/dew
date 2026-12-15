"""A launch's device traffic counted from its kernel's emission (`templates.emission`): the bytes its copies
read past each buffer's whole (its L2 traffic), the bytes a launch stating none moves, and the work of its
walks' trips its place, its parity, its roles' steps, its cluster's CTAs and its programs decide."""

import cProfile
import functools
import tempfile
import types

import jax
import jax.numpy as jnp
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn import programs
from dew.nn.kernels import generation, verdict_store
from dew.nn.kernels.templates import emission, mosaic
from dew.nn.kernels.templates.cost import Stated


def _row_kernel(body, dtype=jnp.float32, elements: int = 128):
    """The kernel equation of a one-warpgroup launch running `body` over a row of `elements` of `dtype`, its
    output alike, a shared buffer of the row and a barrier."""
    row = jax.ShapeDtypeStruct((elements,), dtype)
    launch = plgpu.kernel(body, out_type=row, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((elements,), dtype), plgpu.Barrier()])
    # A warp_map is another mpmd_map nested inside the launch whose traffic is counted.
    return next(equation for equation in programs.equations(jax.make_jaxpr(launch)(row).jaxpr)
                if equation.primitive in programs.NATIVE_KERNELS)


def _read(source, staged, barrier, times: int = 1):
    """`source` copied into `staged` `times` times, each copy awaited at `barrier`."""
    for _ in range(times):
        plgpu.copy_gmem_to_smem(source, staged, barrier)
        plgpu.barrier_wait(barrier)


def _middle_walk(staged, trips) -> None:
    """A walk of `trips` steps, each but its first and its last taking `staged`'s row's exponentials."""
    def step(index, carry):
        index = mosaic.step_index(index)
        pl.when(~(index == 0) & (index + 1 < trips))(lambda: staged.__setitem__(..., jnp.exp(staged[...])))
        return carry

    lax.fori_loop(0, trips, step, 0)


def _stored(staged, out, times: int = 1):
    """`staged` stored to `out` `times` times, each store awaited."""
    for _ in range(times):
        plgpu.copy_smem_to_gmem(staged, out)
        plgpu.wait_smem_to_gmem(0)


@pytest.mark.parametrize(("mode", "coordinate_ops"), [(None, 5), (plgpu.OOBFillMode.PROMISE_IN_BOUNDS, 0)])
def test_only_the_tensor_load_forms_opaque_coordinates(mode, coordinate_ops):
    """With default zero-fill, loading the full contiguous row uses the tensor map; an in-bounds bulk
    copy needs just the pointer and byte count. Both make their own arrival and wait on each turn, and the
    row's read back from shared memory issues an instruction a thread (`transfer_work.accessed`)."""
    def body(row, out, staged, barrier):
        for phase in range(2):
            plgpu.copy_gmem_to_smem(row, staged, barrier, oob_mode=mode)
            plgpu.barrier_wait(barrier, phase=phase)
        out[...] = staged[...]

    with generation.assumed("sm90"):
        work = emission.launch_work(_row_kernel(body), Stated(steps=0))
    assert work.control == 128 * (2 * (1 + 1 + coordinate_ops + 2) + 1)


def test_a_walks_end_trip_its_guard_reads_no_parity_of_is_counted_once():
    """A walk of a data-decided trip count whose every step but its first and its last takes a row's
    exponentials: its guard reads which trip it is, never its parity, so its last trip, at a parity its stop
    leaves open, is counted once, the other parity's the same count to the bit (as a steady trip's other
    parity is, `ranges.Place.consulted`): a steady trip and its first, last and one trips, where both of the
    last trip's parities were counted."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        _middle_walk(staged, staged[0].astype(jnp.int32))
        _stored(staged, out)

    kernel, profile = _row_kernel(body), cProfile.Profile()
    with tempfile.TemporaryDirectory() as apart, verdict_store.verdicts_kept_in(apart):
        emission._COUNTED.clear()
        work = profile.runcall(emission.launch_work, kernel, Stated(steps=8))
    trips = sum(entry.callcount for entry in profile.getstats() if isinstance(entry.code, types.CodeType)
                and entry.code.co_name == "trip" and entry.code.co_filename.endswith("emission.py"))
    assert (trips, work.exponentials) == (4, 128 * 6), (trips, work)


@pytest.mark.parametrize("armed", [False, True], ids=["walked", "in-data-decided-arms"])
def test_a_segments_ends_count_at_the_trips_its_own_share_walks(armed):
    """A walk of two segments, a loop each, whose every step but its first and its last takes a row's
    exponentials: stated two steps a program, a step each segment (`Stated.segments`), each loop's one trip
    takes none, where both loops' first and last trips' corrections at the walk's two steps priced -256
    (Train 1536's review, F3); at eight steps, four a segment, each loop's middle two, 512. The same under a
    conditional its data decides, both arms walking both loops (the review of K01-95: the arms' ends merged
    at the whole walk's steps)."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def both(scale):
            _middle_walk(staged, trips)
            _middle_walk(staged, trips)
            staged[0] = staged[0] * scale

        if armed:
            lax.cond(staged[1] > 0, functools.partial(both, 2.0), functools.partial(both, 3.0))
        else:
            both(1.0)
        _stored(staged, out)

    kernel = _row_kernel(body)
    assert [emission.launch_work(kernel, Stated(steps=steps, segments=(0.5, 0.5))).exponentials
            for steps in (2, 8)] == [0, 512]


