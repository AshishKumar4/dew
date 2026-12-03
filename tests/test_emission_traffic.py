"""A launch's device traffic counted from its kernel's emission (`templates.emission`): the bytes its copies
read past each buffer's whole (its L2 traffic), the bytes a launch stating none moves, and the work of its
walks' trips its place, its parity, its roles' steps, its cluster's CTAs and its programs decide."""

import functools

import jax
import jax.numpy as jnp
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from test_emission import _ROW

from dew.nn import programs
from dew.nn.kernels import generation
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
    copy needs just the pointer and byte count. Both make their own arrival and wait on each turn."""
    def body(row, out, staged, barrier):
        for phase in range(2):
            plgpu.copy_gmem_to_smem(row, staged, barrier, oob_mode=mode)
            plgpu.barrier_wait(barrier, phase=phase)
        out[...] = staged[...]

    with generation.assumed("sm90"):
        work = emission.launch_work(_row_kernel(body), Stated(steps=0))
    assert work.control == 128 * 2 * (1 + 1 + coordinate_ops + 2)


def test_a_launch_stating_no_bytes_moves_each_buffer_its_body_touches_once():
    """A launch stating no bytes (`Stated.bytes_accessed` None) moves each buffer its body touches once,
    whichever access takes it: its 512-byte row copied in three times, a 64-byte row of statistics loaded
    into registers (`plgpu.load`, as a backward reads its forward's row statistics: audit C3), its 512-byte
    output stored; an operand it never touches moves nothing. A statement of its bytes stands where given (a
    laid recurrence's part of a buffer)."""
    row, stats = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((16,), jnp.float32)

    def body(row, stats, unused, out, staged, barrier):
        del unused
        _read(row, staged, barrier, times=3)
        staged[pl.ds(0, 16)] = plgpu.load(stats) * 2.0
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=row, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.Barrier()])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(row, stats, row).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=0)).device_bytes == 512 + 64 + 512
    assert emission.launch_work(kernel, Stated(steps=0, bytes_accessed=100)).device_bytes == 100


@pytest.mark.parametrize("tracked", [None, plgpu.CopyPartition.REPLICATED], ids=["multicast", "replicated"])
def test_a_multicast_loads_device_reads_are_each_ctas_share(tracked):
    """A cluster of two CTAs loading a 512-byte row three times multicast between them (each CTA its half,
    every one's shared memory the whole, as Mosaic GPU splits a collective load not partitioned: its leader
    tracking it replicated or not) reads it three times a cluster, 2,560 bytes past it over two clusters,
    and each CTA's shared memory takes the whole row each time and its store's (row 14275: each CTA counted
    at its place, its whole row read twice a cluster; the review of K01-88: a replicated load so too)."""
    def body(row, out, staged, barrier, met):
        for _ in range(3):
            plgpu.copy_gmem_to_smem(row, staged, barrier, collective_axes="cluster", leader_tracked=tracked)
            if tracked is None:
                plgpu.barrier_wait(barrier)
                continue
            # A replicated load's completions its leader's alone: the cluster meets past its wait.
            pl.when(lax.axis_index("cluster") == 0)(lambda: plgpu.barrier_wait(barrier))
            plgpu.barrier_arrive(met)
            plgpu.barrier_wait(met)
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=_ROW, grid=(2,), grid_names=("programs",), cluster=(2,),
                          cluster_names=("cluster",), num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.Barrier(),
                                         plgpu.ClusterBarrier(collective_axes=("cluster",))])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(_ROW).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    work = emission.launch_work(kernel, Stated(steps=0))
    assert (work.l2_bytes, work.shared_bytes) == (2 * 3 * 512 - 512, 4 * 3 * 512 + 4 * 512)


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


