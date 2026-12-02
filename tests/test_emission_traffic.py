"""A launch's device traffic counted from its kernel's emission (`templates.emission`): the bytes its copies
read past each buffer's whole (its L2 traffic), the bytes a launch stating none moves, and the work of its
walks' trips its place, its parity, its roles' steps, its cluster's CTAs and its programs decide."""

import functools
import itertools

import jax
import jax.numpy as jnp
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from test_emission import _ROW

from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import cost, emission, emitted, mosaic, mosaic_sm80, persistent, rings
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


def _l2_bytes(body, dtype=jnp.float32, elements: int = 128, stated: int = 0) -> float:
    """`_row_kernel`'s launch's L2 bytes (`launch_work`), `stated` its compulsory bytes."""
    kernel = _row_kernel(body, dtype, elements)
    return emission.launch_work(kernel, Stated(steps=0, bytes_accessed=stated)).l2_bytes


@pytest.mark.parametrize(("stores_per_group", "implicit"), [(1, True), (2, False), (4, False)])
def test_four_stores_pay_for_the_groups_they_commit(stores_per_group, implicit):
    """Four disjoint chunks of one staged row, committed individually or in batches, with a single
    drain after all four. Batching reduces flushes, not transfer commands, bytes, or waits."""
    def body(row, out, staged, barrier):
        del barrier
        staged[...] = row[...]
        plgpu.commit_smem()
        for chunk in range(4):
            part = pl.ds(32 * chunk, 32)
            plgpu.copy_smem_to_gmem(staged.at[part], out.at[part], commit_group=implicit)
            if not implicit and (chunk + 1) % stores_per_group == 0:
                plgpu.commit_smem_to_gmem_group()
        plgpu.wait_smem_to_gmem(0)

    with generation.assumed("sm90"):
        work = emission.launch_work(_row_kernel(body), Stated(steps=0))
    # The shared-memory fence costs two instructions, followed by four transfers, one flush per
    # committed group, then the wait_group and its role rendezvous.
    assert work.control == 128 * (2 + 4 + 4 // stores_per_group + 2)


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


def test_a_user_predicate_does_not_branch_around_tensor_coordinate_setup():
    """Both roles reach a predicated load, but only the producer transfers the row and arrives.
    Branching around the load instead skips the coordinate workaround on the other role too."""
    def work(*, branched):
        def body(row, out, staged, ready):
            producer = lax.axis_index("wg") == 0
            if branched:
                pl.when(producer)(lambda: plgpu.copy_gmem_to_smem(row, staged, ready))
            else:
                plgpu.copy_gmem_to_smem(row, staged, ready, predicate=producer)
            plgpu.barrier_wait(ready)
            pl.when(~producer)(lambda: out.__setitem__(..., staged[...]))

        launch = plgpu.kernel(body, out_type=_ROW, num_threads=2, thread_name="wg",
                              scratch_types=[plgpu.SMEM(_ROW.shape, _ROW.dtype), plgpu.Barrier()])
        (kernel,) = [eq for eq in programs.equations(jax.make_jaxpr(launch)(_ROW).jaxpr)
                     if eq.primitive in programs.NATIVE_KERNELS]
        return emission.launch_work(kernel, Stated(steps=0))

    with generation.assumed("sm90"):
        marked, branched = work(branched=False), work(branched=True)
    assert marked.control - branched.control == 5 * 128
    assert marked.shared_bytes == branched.shared_bytes == 512
    assert marked.chains == branched.chains


def test_a_tiles_reads_count_where_the_launch_states_its_tiles_and_an_end_trips_source_hides_none():
    """A launch's tile visits read where it states the tiles its programs visit (`Stated.tiles`), none where
    not, a program perhaps visiting none: a visit copying its 512-byte row twice, three stated, reads 2,560
    bytes past it, unstated none. And a buffer a data-decided walk's first trip alone copies (its place
    decides it) hides no reread of another: three reads of a 512-byte row stand at 1,024 bytes past it (row
    14189's review)."""
    def visits(row, out, staged, barrier):
        def visit(index, carry):
            persistent.tile_index(index)
            _read(row, staged, barrier, times=2)
            return carry

        lax.fori_loop(0, staged[0].astype(jnp.int32), visit, 0)
        _stored(staged, out)

    kernel = _row_kernel(visits)
    assert [emission.launch_work(kernel, Stated(steps=0, bytes_accessed=0, tiles=tiles)).l2_bytes
            for tiles in (None, 3)] == [0, 2560]

    first, second = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)

    def opened(row, other, out, staged, wide, barrier):
        _read(row, staged, barrier, times=3)

        def step(index, carry):
            mosaic.step_index(index)
            lax.cond(index == 0, lambda: _read(other, wide, barrier), lambda: None)
            return carry

        lax.fori_loop(0, staged[0].astype(jnp.int32), step, 0)
        _stored(staged, out)

    launch = plgpu.kernel(opened, out_type=first, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((256,), jnp.float32),
                                         plgpu.Barrier()])
    (walked,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(first, second).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(walked, Stated(steps=4, bytes_accessed=0)).l2_bytes == 1024


def test_a_launchs_reads_past_its_buffers_whole_are_its_l2_traffic_priced_at_the_l2():
    """A launch reading its 512-byte row three times reads 1,024 bytes past the row whole, the one buffer its
    copies read: its L2 traffic (`Work.l2_bytes`), whatever bytes it states its compulsory ones
    (`Work.device_bytes`), its output, written alone, hiding none (row 14209); reading it twice reads 512
    past it, once none, and nor does storing its output twice (a store is no read) or reading back the
    output it wrote (a first read of an output). Its rereads price at the part's measured L2 read plateau (an
    RTX PRO 6000's, M-FS-113) beside its stated bytes at its stream, one memory's two levels, and at none
    where the part measured no L2 (row 14180)."""
    def launched(reads: int, stores: int = 1, back: bool = False):
        def body(row, out, staged, barrier):
            _read(row, staged, barrier, times=reads)
            _stored(staged, out, times=stores)
            _read(out, staged, barrier, times=int(back))

        return body

    row = 128 * 4
    thrice = _row_kernel(launched(3))
    for stated in (0, row, 4 * row):
        work = emission.launch_work(thrice, Stated(steps=0, bytes_accessed=stated))
        assert (work.device_bytes, work.l2_bytes) == (stated, 2 * row)
    assert _l2_bytes(launched(2), stated=row) == row
    for unread in (launched(1), launched(1, stores=2), launched(1, back=True)):
        assert _l2_bytes(unread, stated=row) == 0
    g4, h100 = (generation.gpu_target(kind) for kind in ("NVIDIA RTX PRO 6000 Blackwell Server Edition",
                                                       "NVIDIA H100 80GB HBM3"))
    work = emission.launch_work(thrice, Stated(steps=0, bytes_accessed=2 * row))
    (g4_seconds, g4_unpriced), (h100_seconds, h100_unpriced) = (
        cost.units(work, cost.rates(target, device=True)) for target in (g4, h100))
    assert g4_seconds.device == 2 * row / g4.memory_rate + 2 * row / g4.l2_rate
    assert h100_seconds.device == 2 * row / h100.memory_rate
    assert not any(g4_unpriced) and not any(h100_unpriced)


def test_a_launchs_l2_traffic_is_the_reads_every_path_makes_at_its_buffers_packed_sizes():
    """A launch's L2 traffic is a bound its reads guarantee: a copy under a conditional its data decides reads
    on no path every run takes, so it counts none, its arm's loop of six alike (three reads of its 512-byte
    row, 1,024 bytes past it, whatever its arms copy), and its buffers count the bytes they take, a packed
    FP4 row's 1,024 codes 512 bytes (three reads of it 1,024 past it; Train 1508's F1 and F3)."""
    def guarded(arm):
        def body(row, out, staged, barrier):
            _read(row, staged, barrier, times=3)
            lax.cond(staged[0] > 0, lambda: arm(row, staged, barrier), lambda: None)
            _stored(staged, out)

        return body

    def looped(row, staged, barrier):
        lax.fori_loop(0, 6, lambda step, carry: (_read(row, staged, barrier), carry)[1], 0)

    def thrice(row, out, staged, barrier):
        _read(row, staged, barrier, times=3)
        _stored(staged, out)

    assert _l2_bytes(guarded(_read)) == _l2_bytes(guarded(looped)) == 1024
    assert _l2_bytes(thrice, jnp.float4_e2m1fn, 1024) == 1024


def test_a_copy_its_predicate_or_a_loops_unproven_trip_guards_counts_no_read():
    """A copy guarded by its own predicate reads where the predicate holds, surely only where it is known
    true; a loop no walk marks, its trips its data's, may take none: so neither counts a read (Train 1512's
    review). Three reads of a 512-byte row each count none so guarded, the launch's one read before them
    none past the row, and a predicate known true counts its three, 1,536 bytes past it."""
    def predicated(predicate):
        def body(row, out, staged, barrier):
            _read(row, staged, barrier)
            for _ in range(3):
                # A false predicate skips the copy and its arrival alike, so its wait is the predicate's too.
                flag = predicate(staged)
                plgpu.copy_gmem_to_smem(row, staged, barrier, predicate=flag)
                pl.when(flag)(functools.partial(plgpu.barrier_wait, barrier))
            _stored(staged, out)

        return body

    def looped(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)
        lax.fori_loop(0, trips, lambda step, carry: (_read(row, staged, barrier, times=3), carry)[1], 0)
        _stored(staged, out)

    assert _l2_bytes(predicated(lambda staged: staged[0] > 0)) == _l2_bytes(looped) == 0
    assert _l2_bytes(predicated(lambda staged: True)) == 1536


def test_a_buffer_an_uncounted_loop_alone_reads_hides_no_reread():
    """A launch reading its 512-byte row three times and, in a loop of trips its data decides, once a
    1,024-byte second row reads 1,024 bytes past the first: the loop's read counts none, and nor does its
    buffer's bytes, so the rereads of the buffer its counted copies read stand (row 14209's review)."""
    first, second = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)

    def body(row, other, out, staged, wide, barrier):
        _read(row, staged, barrier, times=3)
        trips = staged[0].astype(jnp.int32)
        lax.fori_loop(0, trips, lambda step, carry: (_read(other, wide, barrier), carry)[1], 0)
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=first, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((256,), jnp.float32),
                                         plgpu.Barrier()])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(first, second).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=0, bytes_accessed=0)).l2_bytes == 1024


def test_a_walk_whose_trips_read_their_place_counts_no_reads():
    """A walk whose trips copy its row as their place decides counts none of their reads, as a bound every
    trip makes holds none of them: one trip may be its first and its last at once (Train 1508's F1). Its first
    and last trips copying the row three times and its steady trip as its data decides, or every trip but one
    both first and last copying it twice, a walk of one trip makes no reread, and the launch's one read
    before the walk none past its row and output."""
    def walked(step_reads):
        def body(row, out, staged, barrier):
            _read(row, staged, barrier)
            trips = staged[0].astype(jnp.int32)

            def step(index, carry):
                mosaic.step_index(index)
                step_reads(index, trips, functools.partial(_read, row, staged, barrier), staged)
                return carry

            lax.fori_loop(0, trips, step, 0)
            _stored(staged, out)

        return body

    def ends(index, trips, read, staged):
        def thrice():
            read(times=3)

        def inner():
            lax.cond(index + 1 < trips, lambda: lax.cond(staged[1] > 0, thrice, lambda: None), thrice)

        lax.cond(index == 0, thrice, inner)

    def apart(index, trips, read, staged):
        def twice():
            read(times=2)

        lax.cond(index != 0, twice, lambda: lax.cond(index + 1 < trips, twice, lambda: None))

    for step_reads in (ends, apart):
        work = emission.launch_work(_row_kernel(walked(step_reads)), Stated(steps=1, bytes_accessed=0))
        assert work.l2_bytes == 0, step_reads.__name__


def test_a_buffers_rereads_are_its_own_reads_past_its_own_whole():
    """A launch reading its 512-byte row three times and half of a 1,024-byte second row once reads 1,024
    bytes past the first row, none past the second: each buffer's reads pass its own whole, so the second's
    unread half hides none of the first's rereads (Train 1520's review, F3: 512 summed together). And a
    second row a tile visit alone reads, where the launch states no tiles (its tiles' reads none), hides none
    of them either."""
    first, second = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)

    def halved(row, other, out, staged, barrier):
        _read(row, staged, barrier, times=3)
        _read(other.at[pl.ds(0, 128)], staged, barrier)
        _stored(staged, out)

    def visited(row, other, out, staged, barrier):
        _read(row, staged, barrier, times=3)

        def visit(index, carry):
            persistent.tile_index(index)
            _read(other.at[pl.ds(0, 128)], staged, barrier, times=2)
            return carry

        lax.fori_loop(0, staged[0].astype(jnp.int32), visit, 0)
        _stored(staged, out)

    for body in (halved, visited):
        launch = plgpu.kernel(body, out_type=first, num_threads=1, thread_name="wg",
                              scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.Barrier()])
        (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(first, second).jaxpr)
                     if equation.primitive.name in ("mpmd_map", "pallas_call")]
        assert emission.launch_work(kernel, Stated(steps=0)).l2_bytes == 1024, body.__name__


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


def test_a_tpu_launch_stating_no_bytes_moves_its_operands_its_body_copies_and_reads_not_its_scratch():
    """A TPU core's launch stating no bytes moves each operand its body copies from HBM (its 4 KiB block) or
    reads in scalar memory (its 32-byte table) and its 4 KiB output its copy writes, each once; its scratch,
    which its body writes, is no buffer of the launch's (`GridMapping.num_scratch_operands`)."""
    from jax.experimental.pallas import tpu as pltpu

    block, table = jax.ShapeDtypeStruct((8, 128), jnp.float32), jax.ShapeDtypeStruct((8,), jnp.int32)

    def body(table, x, out, staged, scratch, semaphore):
        copy = pltpu.make_async_copy(x, staged, semaphore)
        copy.start()
        copy.wait()
        scratch[...] = staged[...] * table[0].astype(jnp.float32)
        back = pltpu.make_async_copy(scratch, out, semaphore)
        back.start()
        back.wait()

    launch = pl.pallas_call(
        body, out_shape=block,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32), pltpu.VMEM((8, 128), jnp.float32),
                        pltpu.SemaphoreType.DMA])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(table, block).jaxpr)
                 if equation.primitive.name == "pallas_call"]
    assert emission.launch_work(kernel, Stated(steps=0)).device_bytes == 32 + 4096 + 4096


def test_a_walks_work_an_idle_share_skips_counts_at_the_steps_whose_share_issues():
    """A walk's work under a consumer's share's predicate (`Issuer.issued_unless`: a share past its group's
    rows issues none) counts at the steps whose share issues, which its launch states (`Stated.issued`), the
    rest at every step: of eight steps, six issuing a 128-wide row's exponentials and each its 128 fused
    multiply-adds, six of the exponentials and eight of the multiply-adds; stated none, eight of each (row
    14227: a dense 192-row product's four scheduled shares, three issuing)."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))

    def body(row, out, staged, barrier):
        _read(row, staged, barrier)

        def step(index, value):
            mosaic.step_index(index)
            value = value * 2.0 + 1.0
            return family.issued_unless(staged[1] > 0, value, lambda: jnp.exp(value))

        staged[...] = lax.fori_loop(0, staged[0].astype(jnp.int32), step, staged[...])
        _stored(staged, out)

    kernel = _row_kernel(body)
    counts = [(work.exponentials, work.fused_multiply_adds) for work in (
        emission.launch_work(kernel, Stated(steps=8, issued=issued)) for issued in (6, None))]
    assert counts == [(6 * 128, 8 * 128), (8 * 128, 8 * 128)]

    # Its estimate, which XLA and Dew's FLOP count read, its counted work rounded: 63 of 90 steps issuing
    # (a share no binary fraction states) state 63 rows' exponentials, where a truncation stated a unit
    # short (the review of row 14227's GEMM head: a grouped walk's FLOPs one short).
    launch = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.Barrier()])
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=90, issued=63)))(_ROW)
    assert [equation.params["cost_estimate"].transcendentals for equation in programs.equations(traced.jaxpr)
            if "cost_estimate" in equation.params] == [63 * 128]


def test_a_share_whose_issue_the_count_knows_counts_as_it_runs():
    """A share's predicate the count holds (a warpgroup's index decides it idle) issues nothing, whatever its
    launch states; and a share's predicate within its own issuing arm is known to issue there: a step whose
    issuing arm issues a second product under the same share's predicate counts both at the six of eight
    steps whose share issues, not the inner at their square (the review of k01-86)."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))

    def walked(issue):
        def body(row, out, staged, barrier):
            _read(row, staged, barrier)

            def step(index, value):
                mosaic.step_index(index)
                return issue(value, staged[1] > 0)

            staged[...] = lax.fori_loop(0, staged[0].astype(jnp.int32), step, staged[...])
            _stored(staged, out)

        return body

    def known(value, idle):
        del idle
        return family.issued_unless(lax.axis_index("wg") == 0, value, lambda: jnp.exp(value))

    def nested(value, idle):
        def outer():
            once = jnp.exp(value)
            return family.issued_unless(idle, once, lambda: jnp.exp(once))

        return family.issued_unless(idle, value, outer)

    exponentials = [emission.launch_work(_row_kernel(walked(issue)), Stated(steps=8, issued=6)).exponentials
                    for issue in (known, nested)]
    assert exponentials == [0, 6 * 2 * 128]


@pytest.mark.parametrize(("copied", "whole"), [(128, 128), (256, 512)], ids=["alike rows", "a wider half"])
def test_a_buffer_one_role_reads_takes_none_of_anothers_reads(copied, whole):
    """Two warpgroups each copying a buffer of their own once a step, one step each, reread neither: each
    buffer's reads are the reads the roles copying it make, each at its own steps, none of the other role's.
    Each a 512-byte row (the review of k01-86: each buffer at the busiest role's count read twice, 1,024
    bytes past them), or the first 1,024 bytes of a 2,048-byte buffer beside the other's 512-byte row (Train
    1527's review, K-F2: the busiest role's reads at every step, shared by the roles' read ratio, read the
    row as 683 bytes, 171 past it)."""
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def body(one, other, out, staged, held, barrier):
        def step(index, carry):
            mosaic.step_index(index)
            lax.cond(lax.axis_index("wg") == 0, lambda: _read(one.at[pl.ds(0, copied)], held, barrier),
                     lambda: _read(other, staged, barrier))
            return carry

        lax.fori_loop(0, staged[0].astype(jnp.int32), step, 0)
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=row, num_threads=2, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((copied,), jnp.float32),
                                         plgpu.Barrier()])
    jaxpr = jax.make_jaxpr(launch)(jax.ShapeDtypeStruct((whole,), jnp.float32), row).jaxpr
    (kernel,) = [equation for equation in programs.equations(jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=2)).l2_bytes == 0


def _three_or_given(role, given):
    """Three trips for the first warpgroup, a branch its place decides; its count, `given`, for any other."""
    return lax.cond(role == 0, lambda count: jnp.int32(3), lambda count: count, given)


@pytest.mark.parametrize(("trips", "readers", "reread"), [
    (lambda role, given: jnp.where(role == 0, 1, 3), 1, 0),
    (_three_or_given, 1, 1024),
    (lambda role, given: given + 2 * role, 1, 0),
    (lambda role, given: given, 2, 1536),
], ids=["one step of four", "three steps proven beside its data's", "steps its data decides",
        "both reading alike"])
def test_a_buffer_its_roles_read_is_reread_as_far_as_their_proven_steps_entail(trips, readers, reread):
    """Two warpgroups walking four steps together, the first `readers` of them copying a 512-byte row each
    step, the trips of each given by its range (a count read from an input, `given`, where its data decides
    them). The first walking one step and the second three: the row read once, no reread (Train 1536's
    review, F1: an equal split read it twice, 512 bytes past it). The first proven to walk three, the
    second its data's one: the row read three times at least, 1,024 bytes past it. Each walking steps its
    data decides (one and three, its count one): no split is proven, so no reread is charged that some split
    does not make. Both reading alike: four reads however the steps split, 1,536 bytes past it."""
    row, counted = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.int32)

    def body(source, counts, out, staged, held, barriers, given):
        role = lax.axis_index("wg")
        # The counts copied once, by the first, every role awaiting them; each reader its own row and barrier,
        # the first alone storing its row.
        pl.when(role == 0)(lambda: plgpu.copy_gmem_to_smem(counts, held, given))
        plgpu.barrier_wait(given)

        def step(index, carry):
            mosaic.step_index(index)
            pl.when(role < readers)(lambda: _read(source, staged.at[role], barriers.at[role]))
            return carry

        lax.fori_loop(0, trips(role, held[0]), step, 0)
        pl.when(role == 0)(lambda: _stored(staged.at[0], out))

    launch = plgpu.kernel(body, out_type=row, num_threads=2, thread_name="wg",
                          scratch_types=[plgpu.SMEM((2, 128), jnp.float32), plgpu.SMEM((4,), jnp.int32),
                                         plgpu.Barrier(num_barriers=2), plgpu.Barrier()])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(row, counted).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=4)).l2_bytes == reread


def test_a_split_between_two_data_dependent_walks_cannot_force_a_reread():
    """The first role walks one nonreading step. The second reads one row n times, then walks
    3-n nonreading steps. At n=1 the row is read exactly once, though the total trip count is four."""
    row = jax.ShapeDtypeStruct((128,), jnp.float32)
    counts = jax.ShapeDtypeStruct((4,), jnp.int32)

    def body(source, sizes, out, staged, held, barrier, ready):
        role = lax.axis_index("wg")
        pl.when(role == 0)(lambda: plgpu.copy_gmem_to_smem(sizes, held, ready))
        plgpu.barrier_wait(ready)
        n = held[0]

        def reading(i, carry):
            mosaic.step_index(i)
            pl.when(role == 1)(lambda: _read(source, staged, barrier))
            return carry

        def other(i, carry):
            mosaic.step_index(i)
            return carry

        lax.fori_loop(0, lax.cond(role == 0, lambda: 1, lambda: n), reading, 0)
        lax.fori_loop(0, lax.cond(role == 0, lambda: 0, lambda: 3 - n), other, 0)
        pl.when(role == 1)(lambda: _stored(staged, out))

    scratch = [plgpu.SMEM(row.shape, row.dtype), plgpu.SMEM(counts.shape, counts.dtype),
               plgpu.Barrier(), plgpu.Barrier()]
    launch = plgpu.kernel(body, out_type=row, num_threads=2, thread_name="wg", scratch_types=scratch)
    (kernel,) = [eq for eq in programs.equations(jax.make_jaxpr(launch)(row, counts).jaxpr)
                 if eq.primitive in programs.NATIVE_KERNELS]
    assert emission.launch_work(kernel, Stated(steps=4)).l2_bytes == 0


@pytest.mark.parametrize("programs_per_grid", [1, 2])
@pytest.mark.parametrize("proofs", [((2, None, None, 0), (None, None, 1, 2)),
                                    ((0, None, None, None), (None, None, 0, None))])
def test_walked_reads_match_the_minimum_over_feasible_loop_counts(programs_per_grid, proofs):
    """A known read need not have a known neighbouring loop. Enumerate all small allocations of
    the remaining trips across two roles: unequal weights estimate issue, but only actual segment
    totals constrain which loops must read. A total upper bound cannot force even one extra read."""
    rates = ((3, 1, 2, 5), (2, 0, 4, 1))
    walks = [tuple(cost.Work(device_reads=(rate,)) for rate in row) for row in rates]
    roles = tuple(emitted.Role(cost.Work(), row, proven=known)
                  for row, known in zip(walks, proofs, strict=True))
    measured = emitted.Emitted(roles, segments=(0.25, 0.75))
    unknown = [(r, i) for r, role in enumerate(proofs) for i, count in enumerate(role) if count is None]
    by_segment, by_total = {}, {}
    for allocation in itertools.product(range(4), repeat=len(unknown)):
        if sum(allocation) > 3:
            continue
        counts = [[(count or 0) * programs_per_grid for count in role] for role in proofs]
        for (r, i), count in zip(unknown, allocation, strict=True):
            counts[r][i] = count
        totals = tuple(sum(sum(row[i:i + 2]) for row in counts) for i in (0, 2))
        reads = sum(sum(c * r for c, r in zip(row, rate, strict=True))
                    for row, rate in zip(counts, rates, strict=True))
        by_segment[totals] = min(reads, by_segment.get(totals, reads))
        by_total[sum(totals)] = min(reads, by_total.get(sum(totals), reads))

    for totals, least in by_segment.items():
        stated = Stated(steps=sum(totals), segments=cost.SegmentSteps(totals))
        assert measured.read(0, stated, programs_per_grid) == least
    for steps, least in by_total.items():
        assert measured.read(0, Stated(steps, segments=(0.25, 0.75)), programs_per_grid) == least
    assert measured.read(0, Stated(max(by_total), bounded=True), programs_per_grid) == min(by_total.values())


def test_merged_warps_and_branches_charge_only_reads_shared_by_their_possible_walks():
    """A warp splits four trips between two loops that both read the same row. Its enclosing
    warpgroup must read the row four times irrespective of the split. In a data-dependent branch
    an arm with no reading loops instead makes the guaranteed repeated traffic zero."""
    def split(row, out, staged, barrier, *, branched):
        _read(row, staged, barrier)
        count = staged[0].astype(jnp.int32)

        def work(trips, *, reads):
            def step(index, carry):
                mosaic.step_index(index)
                if reads:
                    _read(row, staged, barrier)
                return carry
            lax.fori_loop(0, trips, step, 0)

        def both():
            work(count, reads=True)
            work(4 - count, reads=not branched)

        if branched:
            work(jnp.int32(1), reads=False)
            lax.cond(staged[1] > 0, both, lambda: work(4, reads=False))
        else:
            @plgpu.warp_map
            def _(warp):
                pl.when(warp == 0)(both)
        _stored(staged, out)

    for branched, steps, repeated_bytes in ((False, 4, 2048), (True, 5, 0)):
        kernel = _row_kernel(functools.partial(split, branched=branched))
        assert emission.launch_work(kernel, Stated(steps=steps)).l2_bytes == repeated_bytes


def test_a_launch_stating_no_bytes_moves_its_blocked_buffers_whole_and_an_aliased_one_once():
    """A call of two programs, each a 4 KiB block of a 8 KiB input and output (`BlockSpec`), stating no
    bytes, moves both whole, 16 KiB, not a program's blocks (the review of k01-86); its output aliased to its
    input (`input_output_aliases`) one buffer, 8 KiB."""
    whole = jax.ShapeDtypeStruct((16, 128), jnp.float32)

    def body(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2.0

    def moved(aliases) -> float:
        launch = pl.pallas_call(body, out_shape=whole, grid=(2,),
                                in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
                                out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
                                input_output_aliases=aliases)
        (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(whole).jaxpr)
                     if equation.primitive.name == "pallas_call"]
        return emission.launch_work(kernel, Stated(steps=0)).device_bytes

    assert [moved({}), moved({0: 0})] == [16384, 8192]


def test_a_buffer_a_loops_first_trip_alone_reads_is_moved():
    """A buffer a loop of no walk reads on its first trip alone (its place decides it), stating no bytes, is
    moved once beside its row and output, 1,024 bytes of a 256-wide row (the review of k01-86: no count of
    the loop's work visits that trip); one its first trip reads at an odd index, which a range from 0 never
    takes, is not (the review of K01-88: that trip tried at either parity)."""
    first, second = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)

    def body(row, other, never, out, staged, wide, barrier):
        _read(row, staged, barrier)

        def trip(index, carry):
            def opened():
                _read(other, wide, barrier)
                lax.cond(lax.rem(index, 2) == 1, lambda: _read(never, staged, barrier), lambda: None)

            lax.cond(index == 0, opened, lambda: None)
            return carry

        lax.fori_loop(0, staged[0].astype(jnp.int32), trip, 0)
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=first, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((256,), jnp.float32),
                                         plgpu.Barrier()])
    jaxpr = jax.make_jaxpr(launch)(first, second, first).jaxpr
    (kernel,) = [equation for equation in programs.equations(jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=0)).device_bytes == 512 + 1024 + 512


def test_a_buffer_a_loops_odd_last_trip_alone_reads_is_moved():
    """A buffer a loop of no walk reads on its last trip alone where that trip is odd (its place and its
    parity decide it), stating no bytes, is moved once beside its row and output, 1,024 bytes of a 256-wide
    row (Train 1527's review, K-F3: the end trips were tried at even parity alone); a buffer its last trip
    reads at a remainder no parity gives is not: each guard is read at the trip, not both its arms taken."""
    first, second = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)

    def body(row, other, never, out, staged, wide, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def trip(index, carry):
            def last():
                parity = lax.rem(index, 2)
                lax.cond(parity == 1, lambda: _read(other, wide, barrier), lambda: None)
                lax.cond(parity == 2, lambda: _read(never, staged, barrier), lambda: None)

            lax.cond(index + 1 < trips, lambda: None, last)
            return carry

        lax.fori_loop(jnp.int32(0), trips, trip, 0)
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=first, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((256,), jnp.float32),
                                         plgpu.Barrier()])
    jaxpr = jax.make_jaxpr(launch)(first, second, first).jaxpr
    (kernel,) = [equation for equation in programs.equations(jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=0)).device_bytes == 512 + 1024 + 512


def test_a_guard_on_a_weak_counters_place_is_read_at_each_trip():
    """A walk over a range from a Python 0 (its counter weakly typed, so `index + 1 < trips` casts it to the
    stop's strong type) whose every step but the last takes a row's exponentials, and every step reads its
    512-byte row: its guard read at each trip's place through that cast, its four steps take three rows'
    (Train 1527's review, K-F3: the cast lost the place, both arms taken at every trip, four rows), and
    its reads every trip makes count, four past the row's first, 2,048 bytes (the review of K01-88: a trip
    that read its place had counted no read)."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def step(index, carry):
            index = mosaic.step_index(index)
            _read(row, staged, barrier)
            pl.when(index + 1 < trips)(lambda: staged.__setitem__(..., jnp.exp(staged[...])))
            return carry

        lax.fori_loop(0, trips, step, 0)
        _stored(staged, out)

    work = emission.launch_work(_row_kernel(body), Stated(steps=4))
    assert (work.exponentials, work.l2_bytes) == (3 * 128, 4 * 512)


def test_a_clusters_ctas_each_count_their_own_work_and_the_leaders_alone_once():
    """A launch of two clusters of two CTAs (a tcgen05 pair's), each CTA finishing its own 128-wide row a
    tile (a persistent tile loop's exponentials) and the cluster's leader alone taking a row's square roots:
    each CTA counted at its place in the cluster, three stated tiles' finishes are both CTAs' (3 x 2 x 128)
    and the leader's square roots each cluster's once (2 x 128), where one CTA counted alone took half the
    finishes and its leader's branch at every CTA; its programs the launch's four CTAs, each a
    multiprocessor's (row 14275, Train 1526's review F5)."""
    def body(out, staged):
        del out

        def visit(index, carry):
            persistent.tile_index(index)
            staged[...] = jnp.exp(staged[...])
            return carry

        lax.fori_loop(0, staged[0].astype(jnp.int32), visit, 0)
        pl.when(lax.axis_index("cluster") == 0)(lambda: staged.__setitem__(..., jnp.sqrt(staged[...])))

    launch = plgpu.kernel(body, out_type=_ROW, grid=(2,), grid_names=("programs",), cluster=(2,),
                          cluster_names=("cluster",), num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32)])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)().jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=0, tiles=3)).exponentials == (3 * 2 + 2) * 128
    assert emission.launch_programs(kernel) == 4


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


def test_a_walks_reads_are_bounded_a_step_at_the_steps_each_trip_marks():
    """A walk whose trips each copy its 512-byte row once and mark a step, its last trip marking a second (two
    trips of three steps): a step's reads bounded at the least a step of any trip makes, a last trip's row
    over its two steps, so three steps read 768 bytes past the row's first read, where each trip's row
    counted over the steady trip's one step read 1,536, a third trip's no run takes (the review of
    K01-88)."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def step(index, carry):
            index = mosaic.step_index(index)
            _read(row, staged, barrier)

            def marked_again():
                # Its last trip's second step.
                staged[0] = staged[0] + mosaic.step_index(index).astype(jnp.float32)

            pl.when(~(index + 1 < trips))(marked_again)
            return carry

        lax.fori_loop(0, trips, step, 0)
        _stored(staged, out)

    assert emission.launch_work(_row_kernel(body), Stated(steps=3)).l2_bytes == 768


def test_a_one_trip_ranges_parity_is_its_known_stops():
    """A loop from a start its data decides to a stop of 1, whose one trip alone (its first and its last)
    reads a 256-wide buffer at an odd index: a range of one takes index 0 alone, so the buffer is never
    moved, its row and output alone (the review of K01-88: the one trip tried at either parity)."""
    first, second = jax.ShapeDtypeStruct((128,), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)

    def body(row, other, out, staged, wide, barrier):
        _read(row, staged, barrier)
        lo = staged[0].astype(jnp.int32)

        def trip(index, carry):
            def only():
                lax.cond(lax.rem(index, 2) == 1, lambda: _read(other, wide, barrier), lambda: None)

            lax.cond((index == lo) & ~(index + 1 < 1), only, lambda: None)
            return carry

        lax.fori_loop(lo, 1, trip, 0)
        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=first, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.SMEM((256,), jnp.float32),
                                         plgpu.Barrier()])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(first, second).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=0)).device_bytes == 512 + 512


def test_a_walks_end_trips_count_as_many_as_each_program_walks():
    """A walk whose every step but its first and its last takes a row's exponentials: at four steps a
    program its middle two's (256), at one its one trip none, where both end trips' corrections taken from a
    one-step program's walk priced it at -128 (row 14298)."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        _middle_walk(staged, staged[0].astype(jnp.int32))
        _stored(staged, out)

    kernel = _row_kernel(body)
    assert [emission.launch_work(kernel, Stated(steps=steps)).exponentials for steps in (4, 1)] == [256, 0]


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


def test_data_decided_arms_take_their_own_ends_never_two_arms_together():
    """Under a conditional its data decides, one arm takes a row's exponentials on its first segment's first
    and last trips alone and the other on its second segment's: at eight stated steps, four a segment, each
    arm issues 256 and the launch the most of either, not both arms' ends added (the second review of
    K01-95: 512)."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def walk(trips, ends: bool):
            def step(index, carry):
                index = mosaic.step_index(index)
                if ends:
                    pl.when(index == 0)(lambda: staged.__setitem__(..., jnp.exp(staged[...])))
                    pl.when(~(index + 1 < trips))(lambda: staged.__setitem__(..., jnp.exp(staged[...])))
                return carry

            lax.fori_loop(0, trips, step, 0)

        def arm(first: bool):
            walk(trips, ends=first)
            walk(trips, ends=not first)

        lax.cond(staged[1] > 0, functools.partial(arm, first=True), functools.partial(arm, first=False))
        _stored(staged, out)

    kernel = _row_kernel(body)
    assert emission.launch_work(kernel, Stated(steps=8, segments=(0.5, 0.5))).exponentials == 256


def test_a_producers_stream_steps_as_often_as_a_walking_consumers_share():
    """A producer streaming its consumer's ring a step a trip (`rings.streamed`'s `stream_index`) takes its
    step's work as many times as the walking consumer steps, its loop's trips the launch's stated steps over
    its walking warpgroups: eight steps, a row's exponentials each, where its loop counted once a program
    took one row's (the review of K01-95, R1: a producer's copies and control once a program)."""
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def body(source, out, staged, barrier):
        _read(source, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        @pl.when(lax.axis_index("wg") == 0)
        def _():
            def walk(index, carry):
                staged[0] = staged[0] + mosaic.step_index(index).astype(jnp.float32)
                return carry

            lax.fori_loop(0, trips, walk, 0)

        @pl.when(lax.axis_index("wg") == 1)
        def _():
            def stream(index, carry):
                staged[...] = jnp.exp(staged[...] + rings.stream_index(index).astype(jnp.float32))
                return carry

            lax.fori_loop(0, trips, stream, 0)

        _stored(staged, out)

    launch = plgpu.kernel(body, out_type=row, num_threads=2, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32), plgpu.Barrier()])
    (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(row).jaxpr)
                 if equation.primitive.name in ("mpmd_map", "pallas_call")]
    assert emission.launch_work(kernel, Stated(steps=8)).exponentials == 8 * 128


def test_a_data_decided_arms_of_as_many_walk_loops_keep_their_segments():
    """Under a conditional its data decides, arms each walking two loops (a causal walk's whole tiles, then
    its masked ones) walk them loop by loop, so a launch stating its walk's two segments takes each at its
    share: one exponential a row a step in the first and two in the second, at shares of three quarters and
    a quarter, 1.25 rows a step (Train 1536's review, F4: folded to one walk, its two segments refused)."""
    def armed(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def walked(times):
            def step(index, carry):
                mosaic.step_index(index)
                for _ in range(times):
                    staged[...] = jnp.exp(staged[...])
                return carry

            lax.fori_loop(0, trips, step, 0)

        def both(scale):
            walked(1)
            walked(2)
            staged[0] = staged[0] * scale

        lax.cond(staged[1] > 0, functools.partial(both, 2.0), functools.partial(both, 3.0))
        _stored(staged, out)

    work = emission.launch_work(_row_kernel(armed), Stated(steps=4, segments=(0.75, 0.25)))
    assert work.exponentials == 4 * 1.25 * 128


def test_a_walks_ends_ride_with_their_own_work_where_its_trips_are_not_its_steps():
    """A walk's end work where its trips are not each a step (a last trip marking none, its exponentials
    there alone, its trips one past its steps): a walk of one marked step, two trips, takes its last trip's
    128 (the review of K01-90: taken as a one-trip program's, none), and an empty one, its one trip the
    drain at its first, none (the review's second round: every program charged its last trip's)."""
    def drained(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def step(index, carry):
            pl.when(index + 1 < trips)(lambda: staged.__setitem__(
                0, staged[0] + mosaic.step_index(index).astype(jnp.float32)))
            pl.when(~(index + 1 < trips) & ~(index == 0))(
                lambda: staged.__setitem__(..., jnp.exp(staged[...])))
            return carry

        lax.fori_loop(0, trips, step, 0)
        _stored(staged, out)

    kernel = _row_kernel(drained)
    assert [emission.launch_work(kernel, Stated(steps=steps)).exponentials for steps in (1, 0)] == [128, 0]


def test_a_data_decided_arms_walk_ends_envelope_with_its_own_work():
    """Under a conditional its data decides, an arm's walk ends envelope with its own work: an arm taking a
    row's exponentials on its walk's first trip beside one taking them before its walk takes 128 at four
    steps, not one arm's work and the other's ends (the review of K01-90: 256)."""
    def armed(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def walked(first):
            def step(index, carry):
                index = mosaic.step_index(index)
                if first:
                    pl.when(index == 0)(lambda: staged.__setitem__(..., jnp.exp(staged[...])))
                return carry

            lax.fori_loop(0, trips, step, 0)

        def before():
            staged[...] = jnp.exp(staged[...])
            walked(first=False)

        lax.cond(staged[1] > 0, functools.partial(walked, first=True), before)
        _stored(staged, out)

    assert emission.launch_work(_row_kernel(armed), Stated(steps=4)).exponentials == 128


@pytest.mark.parametrize(("guard", "counts"), [
    ("only", [0, 128, 0]),
    ("first", [0, 128, 128]),
], ids=["one-trip", "first-trip"])
def test_a_data_decided_arms_walk_ends_count_at_the_trips_each_program_walks(guard, counts):
    """Under a conditional its data decides, one arm's walk taking a row's exponentials on its one trip
    alone (a range of one) or on its first, the other's walk none: at none, one and four steps a program,
    the one trip's 128 at one step alone and the first trip's at one or more, none at none (the review of
    K01-90, second round: each arm's ends folded into its work, the one trip's dropped and the first's
    charged at no step)."""
    def body(row, out, staged, barrier):
        _read(row, staged, barrier)
        trips = staged[0].astype(jnp.int32)

        def walked(guarded):
            def step(index, carry):
                index = mosaic.step_index(index)
                if guarded:
                    taken = (index == 0) & ~(index + 1 < trips) if guard == "only" else index == 0
                    pl.when(taken)(lambda: staged.__setitem__(..., jnp.exp(staged[...])))
                return carry

            lax.fori_loop(0, trips, step, 0)

        lax.cond(staged[1] > 0, functools.partial(walked, guarded=True),
                 functools.partial(walked, guarded=False))
        _stored(staged, out)

    kernel = _row_kernel(body)
    assert [emission.launch_work(kernel, Stated(steps=steps)).exponentials for steps in (0, 1, 4)] == counts
