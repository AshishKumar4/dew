"""`dew.nn.kernels.templates.mosaic`'s rings, walks, issuers and stores under Mosaic GPU's interpreter, which
is coverage, not proof (its waits are no-ops); each kernel also lowers here and runs in the GPU gate."""

import contextlib
import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, here, on_a_v5e, on_the_host
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import gate_generations, lowered_for, stated_outputs
from reference_error import ahead_arm, equations

from dew.nn import programs
from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.templates import (
    across,
    assembled,
    block_reads,
    bundles,
    emission,
    handoffs,
    mosaic,
    mosaic_sm80,
    outputs,
    product,
    resources,
    rings,
    stacked,
    stores,
    swizzling,
)

pytestmark = pytest.mark.kernel

BLOCK = (64, 64)
INTERPRETED = plgpu.InterpretGPUParams()
"""Mosaic GPU's own interpreter, which models warpgroups, barriers and shared memory."""
TILES = 3
STAGES = 2


def _one_program(family, name, body, out, interpret):
    """One consumer warpgroup, one program, on the same grid for each product and staging exercise."""
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name=name)


def _first_step(tile):
    """A tile's first step when tile `t` takes `t + 1` steps: the steps the tiles before it took."""
    return tile * (tile + 1) // 2


def _warp_groups(body, shape, interpret, *scratch, groups=2):
    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(shape, jnp.float32), grid=(1,),
                        grid_names=("sm",), num_threads=groups, thread_name="wg",
                        scratch_types=list(scratch), compiler_params=mosaic.compiler_params(),
                        interpret=interpret)


def _ring_sums(x, *, interpret, consumers: int = 1):
    """Each tile's sum of its steps' blocks of `x` (tile `t` takes `t + 1`), streamed through a ring whose
    counter runs across the tiles; with two consumers each sums half the columns."""
    columns = BLOCK[1] // consumers

    def body(x_gmem, out_gmem):
        @functools.partial(pl.run_scoped, **rings.ring(BLOCK, x.dtype, STAGES, consumers=consumers),
                           out_smem=plgpu.SMEM((consumers, BLOCK[0], columns), jnp.float32),
                           collective_axes="wg")
        def _(smem, full, consumed, out_smem):
            ring = rings.Ring(smem, full, consumed)

            def producer(index):
                del index  # one producer warpgroup
                @plgpu.nd_loop((TILES,), collective_axes="sm")
                def _(loop: plgpu.NDLoopInfo):
                    tile = loop.index[0]
                    first = _first_step(tile)

                    @pl.loop(0, tile + 1)
                    def _(step):
                        block = x_gmem.at[pl.ds((first + step) * BLOCK[0], BLOCK[0])]
                        ring.load(ring.turn(first + step), block)

                rings.drain((ring,), jnp.int32(_first_step(TILES)))

            def consumer(wg):
                @plgpu.nd_loop((TILES,), collective_axes="sm")
                def _(loop: plgpu.NDLoopInfo):
                    tile = loop.index[0]
                    first = _first_step(tile)

                    def step_sum(step, total):
                        slot = ring.acquire(ring.turn(first + step))
                        block = slot[:, pl.ds(wg * columns, columns)].astype(jnp.float32)
                        ring.release(ring.turn(first + step))
                        return total + block

                    zero = jnp.zeros((BLOCK[0], columns), jnp.float32)
                    total = jax.lax.fori_loop(0, tile + 1, step_sum, zero)
                    plgpu.wait_smem_to_gmem(0)
                    # Each consumer's own staging buffer: the warpgroups share the scope's allocations.
                    out_smem[wg] = total
                    plgpu.commit_smem()
                    mine = out_gmem.at[tile, :, pl.ds(wg * columns, columns)]
                    plgpu.copy_smem_to_gmem(out_smem.at[wg], mine)
                plgpu.wait_smem_to_gmem(0)

            roles = (handoffs.Role("consumer", consumers), handoffs.Role("producer", weight=0))
            handoffs.Schedule(roles).run(
                consumer=consumer, producer=producer)

    return _warp_groups(body, (TILES, *BLOCK), interpret, groups=consumers + 1)(x)


def _exercise(kernel, *args, native, name, **settings):
    """Both paths check the same outputs. Only the GPU prepares an executable to hand to the run."""
    if not native:
        return kernel(*args, interpret=INTERPRETED, **settings)
    return ahead_arm(jax.jit(functools.partial(kernel, interpret=False, **settings)), name)(*args)


STREAM = jax.ShapeDtypeStruct((_first_step(TILES) * BLOCK[0], BLOCK[1]), jnp.bfloat16)


def _check_ring(consumers, *, native):
    x = np.random.default_rng(0).integers(-64, 64, STREAM.shape).astype(STREAM.dtype)
    summed = _exercise(_ring_sums, x, native=native, name=f"a ring's tile sums: {consumers} consumers",
                       consumers=consumers)
    blocks = np.asarray(x, np.float32).reshape(-1, *BLOCK)
    expected = [blocks[_first_step(t):_first_step(t) + t + 1].sum(0) for t in range(TILES)]
    np.testing.assert_array_equal(np.asarray(summed), np.stack(expected))


@INTERPRETS
@pytest.mark.parametrize("consumers", [1, 2])
def test_a_ring_streams_tiles_of_their_own_trip_counts(consumers):
    _check_ring(consumers, native=False)


@pytest.mark.parametrize("consumers", [1, 2])
def test_the_ring_lowers_for_an_h100(consumers):
    """The ring lowers for an H100 on any host; so does a clustered grid's coordinate read afresh at each
    use (`block_reads.fresh_index`), divided by its cluster's extent."""
    def fresh(o_ref):
        with launches.tracing_body(interpret=False):
            read = functools.partial(block_reads.fresh_index, grid_names=("a", "b", "c"), cluster=(2,))
            total = sum(read("a") for _ in range(consumers + 1)) + read("b") + read("c")
            o_ref[...] = jax.lax.broadcast(total, (128,))

    read = plgpu.kernel(fresh, out_type=jax.ShapeDtypeStruct((128,), jnp.int32), grid=(2, 3, 4),
                        grid_names=("a", "b", "c"), cluster=(2,), cluster_names=("pair",))
    def both(x):
        return _ring_sums(x, interpret=False, consumers=consumers), read()

    kept: list = []
    lowered_for(both, (STREAM,), "sm90", kept=kept)
    reads = [fn for equation in programs.equations(kept[0].jaxpr.jaxpr)
             if isinstance(fn := equation.params.get("mgpu_fn"), block_reads.BlockRead)]
    # Mosaic GPU reverses a grid (its last axis the block's x) and its cluster's extents alike.
    block = block_reads.BlockRead
    expected = [block(2, 1)] * (consumers + 1) + [block(1, 1), block(0, 2)]
    assert reads == expected, reads


@pytest.mark.parametrize("bundle", ["wgmma", "tcgen05", "tcgen05.pair"])
def test_an_operands_parts_stream_as_their_family_copies_a_block(bundle):
    """An fp32 operand's two bf16 parts (`rings.Parted`) stream as one stacked tile, a copy a part, where
    the family copies a block in pieces (H100 TMA, a B200's one CTA), and a stream a part on a tcgen05 pair,
    whose CTAs copy their halves whole (a pair handed its parts stacked refused them)."""
    from dew.nn.kernels.templates import mosaic_sm90, mosaic_sm100

    family = {"wgmma": mosaic_sm90.WGMMA, "tcgen05": mosaic_sm100.RINGS,
              "tcgen05.pair": mosaic_sm100.PAIR}[bundle]
    parted = rings.Parted("keys", 2, family.copies_in_pieces)
    blocks = parted.blocks((64, 128), jnp.bfloat16)
    with generation.assumed("sm100" if bundle.startswith("tcgen05") else "sm90"):
        allocated = family.streams(blocks, 2, 1, swizzles=parted.swizzled(128), copies=parted.copies())
    assert set(allocated) == set(blocks) == set(parted.swizzled(128)) == set(parted.names)
    assert [shape for shape, _ in blocks.values()] == ([(64, 128)] * 2 if bundle == "tcgen05.pair"
                                                      else [(128, 128)])


def a_ring_streams_tiles_of_their_own_trip_counts_on_an_h100(consumers):
    _check_ring(consumers, native=True)


TURNED = {"no active tile": (0, 0, 0), "an odd count": (1, 2, 3), "an inactive tile between": (1, 0, 2, 3)}
"""Ping-pong's tile patterns (`_turned_tiles`): each tile's step count, 0 an inactive tile's."""


def _turned_tiles(steps: tuple[int, ...], *, interpret):
    """Two consumers taking persistent tiles in turn (`mosaic.Turns`), a tile active where `steps[t]` is
    nonzero: its taker stores `t + 1` plus a thousand times its own index; then both meet at a second
    barrier of their own, the kernel's two named-barrier users, and consumer 0 writes the last row."""
    from dew.nn.kernels.templates import mosaic_sm90, persistent

    family, tiles = mosaic_sm90.WGMMA, len(steps)
    named = not interpret

    def body(out_gmem, turn_barriers, meeting, smem):
        def schedule(index):
            # The tile's steps chosen among scalars: a kernel closes over no array constant.
            tile, taken = index[0], jnp.int32(0)
            for at, count in enumerate(steps):
                taken = jnp.where(tile == at, jnp.int32(count), taken)
            return taken > 0, taken, {}, tile

        def issue(wg, tile, walk, *, active):
            del walk, active
            return (jnp.full((128,), tile + 1 + 1000 * wg, jnp.float32),)

        def finish(wg, tile, accumulators, store, *, active):
            del store
            if active is False:
                return
            plgpu.wait_smem_to_gmem(0)
            smem[wg] = accumulators[0]
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(smem.at[wg], out_gmem.at[tile])

        def consumer(wg):
            turns = mosaic.Turns(family, turn_barriers, wg, named=named)
            persistent.consumed(family, (tiles,), schedule, issue, finish, None, wg,
                                lambda counter, scheduled, done: persistent.unwalked(family), axis="sm",
                                turns=turns)
            plgpu.wait_smem_to_gmem(0)
            if named:
                plgpu.barrier_arrive_and_wait(meeting)
            else:
                plgpu.barrier_arrive(meeting)
                plgpu.barrier_wait(meeting)

            @pl.when(wg == 0)
            def _():
                smem[0] = jnp.full((128,), 7.0, jnp.float32)
                plgpu.commit_smem()
                plgpu.copy_smem_to_gmem(smem.at[0], out_gmem.at[tiles])
                plgpu.wait_smem_to_gmem(0)

        consumer(jax.lax.axis_index("wg"))

    meeting = plgpu.CtaBarrier(num_arrivals=2) if named else plgpu.Barrier(num_arrivals=2)
    return _warp_groups(body, (tiles + 1, 128), interpret, family.turn_barriers(2, named=named),
                        meeting, plgpu.SMEM((2, 128), jnp.float32))()


def _check_turns(case, *, native):
    """Only active tiles alternate. The last row records the consumers' separate rendezvous."""
    steps = TURNED[case]
    got = _exercise(functools.partial(_turned_tiles, steps), native=native,
                    name=f"two consumers' turns: {case}")
    active = np.flatnonzero(steps)
    values = active + 1 + 1000 * (np.arange(active.size) % 2)
    wanted = np.broadcast_to(np.r_[values, 7][:, None], (active.size + 1, 128))
    np.testing.assert_array_equal(np.asarray(got)[np.r_[active, len(steps)]], wanted)


@INTERPRETS
@pytest.mark.parametrize("case", sorted(TURNED))
def test_two_consumers_take_their_tiles_in_turn_whatever_tiles_are_active(case):
    _check_turns(case, native=False)


def two_consumers_take_their_tiles_in_turn_on_an_h100(case):
    _check_turns(case, native=True)


EXCHANGED_STEPS = 5


def _exchanged_steps(*, interpret):
    """Two consumers exchanging a block a step at a time at named barriers (`mosaic.Exchange`: FlashAttention
    3's P and dS), each staging its share `step * 10 + consumer + 1` and storing the sum of its reads."""
    from dew.nn.kernels.templates import mosaic_sm90

    def body(out_gmem, staged, read, block, smem):
        consumer = jax.lax.axis_index("wg")
        exchange = mosaic.Exchange(staged, read)

        def step(index, total):
            exchange.claim()
            block[consumer] = jnp.full((128,), 10 * index + consumer + 1, jnp.float32)
            exchange.publish()
            return total + block[0] + block[1]

        smem[consumer] = jax.lax.fori_loop(0, EXCHANGED_STEPS, step, jnp.zeros((128,), jnp.float32))
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(smem.at[consumer], out_gmem.at[consumer])
        plgpu.wait_smem_to_gmem(0)

    tile = plgpu.SMEM((2, 128), jnp.float32)
    return _warp_groups(body, tile.shape, interpret, *mosaic_sm90.WGMMA.exchange(2), tile, tile)()


def _check_exchange(*, native):
    found = _exercise(_exchanged_steps, native=native, name="two consumers' named exchange")
    expected = sum(20 * index + 3 for index in range(EXCHANGED_STEPS))
    np.testing.assert_array_equal(np.asarray(found), np.full((2, 128), expected, np.float32))


@INTERPRETS
def test_two_consumers_exchange_a_block_a_step_at_a_time():
    _check_exchange(native=False)


def two_consumers_exchange_a_block_on_an_h100():
    _check_exchange(native=True)


def _multiplying(family, lhs: str, rhs: str, interpret):
    """A walk's step that multiplies its `lhs` slot by its `rhs` slot into its one accumulator."""
    def step(index, slots, carry, accumulators):
        del index
        (acc,) = accumulators
        return carry, (family.products(acc, slots[lhs], slots[rhs]),)

    return step


@pytest.mark.parametrize("unrolled", [False, True])
@pytest.mark.parametrize("stages", [2, 3, 4, 5])
def test_a_walk_takes_each_step_of_its_range_once_in_order_at_its_turn(stages, unrolled):
    """`rings.stepping`'s loops take steps `lo` to `hi` once each, in order, at their counter's slot and
    rotation, for every start, length and ring origin: rolled a step a trip; unrolled, the partial
    rotations' steps a trip, a whole rotation knowing its steps are the range's. On the host's CPU."""
    taken = []

    def turned(index, turn, *state, before=0):
        taken.append((index, turn.slot, turn.rotation, before))
        return state

    with on_the_host():
        for first in (0, 3):
            for lo in range(first, first + 3 * stages):
                for hi in range(lo, lo + 3 * stages + 1):
                    taken.clear()
                    singly = 0
                    for loop in rings.stepping(turned, lo, hi, first, stages, unrolled=unrolled):
                        run = loop.step
                        for trip in range(int(loop.lo), int(loop.hi)):
                            before = len(taken)
                            run(trip)
                            singly += len(taken) - before == 1
                    assert [step[0] for step in taken] == list(range(lo, hi)), (first, lo, hi)
                    for index, slot, rotation, before in taken:
                        assert (slot, rotation) == ((index - first) % stages, (index - first) // stages)
                        assert index - before >= lo, (first, lo, hi, index)
                    if unrolled:
                        assert singly <= 2 * (stages - 1), (first, lo, hi)
                    else:
                        assert singly == hi - lo


def test_a_pairs_step_is_the_pairs_block_its_ctas_split():
    """A pair's step (`rings.Paired`) is the pair's block, the slot's twice along its CTAs' split, where a
    plain step is the slot's block. On the host's CPU."""
    with on_the_host():
        ref = jax.new_ref(jnp.arange(256 * 512, dtype=jnp.float32).reshape(256, 512))
        block = (64, 128)
        split = rings.viewed((ref, lambda step: rings.Paired((1, step), along=0)), block, 2)
        assert isinstance(split, rings.Split) and split.along == 0 and split.ref.shape == (128, 128)
        np.testing.assert_array_equal(np.asarray(split.ref[...]), np.asarray(ref[128:256, 256:384]))
        plain = rings.viewed((ref, lambda step: (1, step)), block, 2)
        np.testing.assert_array_equal(np.asarray(plain[...]), np.asarray(ref[64:128, 256:384]))


ISSUED = 64


@dataclasses.dataclass(frozen=True)
class _Call:
    """A call an `operands.Issuer` reads: the bundle its products issue by, interpreted."""
    family: mosaic.Family
    interpret: bool = True


def _check_sums(seed: int, *, retired: bool, carried: bool):
    """Issue two products through one staging slot. The first is either scaled or supplied
    in registers to a carried sum. The second always reads the slot."""
    from dew.nn.kernels.templates import mosaic_sm90, operands

    family = mosaic_sm90.FED
    shape = (ISSUED, ISSUED)
    tile = plgpu.SMEM(shape, jnp.bfloat16)

    def body(a, b, c, d, *tail):
        def scoped(staged, right, last):
            right[...], last[...] = b[...], d[...]
            plain = "plain", c[...], operands.Parts((last,), jnp.bfloat16)
            first = operands.Parts((right,), jnp.bfloat16)
            if carried:
                issuer = operands.Issuer(_Call(family), {"registered": 1, "plain": (staged,)})
                terms = (("registered", a[...], first), plain)
                total = issuer.summed(terms, retired=retired, into=family.zeros(shape))
            else:
                issuer = operands.Issuer(_Call(family), {"scaled": (staged,), "plain": (staged,)},
                                         restored=lambda value, k: value * jnp.exp2(k.astype(jnp.float32)))
                scaled = product.Scaled(a[...], tail[0][0])
                total = issuer.summed(iter((("scaled", scaled, first), plain)), retired=retired)
            tail[-1][...] = total

        swizzling.run_scoped(scoped, tile, tile, tile, collective_axes="wg")

    keys = jax.random.split(jax.random.key(seed), 4)
    values = tuple(jax.random.randint(key, shape, -4, 4).astype(jnp.bfloat16) for key in keys)
    exponent = () if carried else (jnp.array([3], jnp.int32),)
    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    run = _one_program(family, "carried" if carried else "issued", body, out, interpret=True)
    a, b, c, d = (np.asarray(x, np.float32) for x in values)
    np.testing.assert_array_equal(np.asarray(run(*values, *exponent)), (1 if carried else 8) * a @ b + c @ d)


@INTERPRETS
@pytest.mark.parametrize("retired", [False, True])
def test_a_scaled_operands_product_is_summed_apart_and_restored(retired):
    _check_sums(2, retired=retired, carried=False)


@INTERPRETS
def test_products_issue_in_place_into_a_carried_accumulator():
    _check_sums(3, retired=True, carried=True)

    # Read a cached tile in the next sum. Its first product must retire before the slot is reused.
    from jax._src.pallas.mosaic_gpu import primitives as gpu
    from jax._src.state import primitives as state

    from dew.nn.kernels.templates import mosaic_sm90, operands

    family = mosaic_sm90.FED
    tile = plgpu.SMEM(BLOCK, jnp.bfloat16)
    spec = jax.ShapeDtypeStruct(BLOCK, jnp.bfloat16)

    def body(x, w, out):
        def scoped(slot, weight):
            weight[...] = w[...]
            issue = operands.Issuer(_Call(family, interpret=False), {"left": [(slot,)]})
            left, right = x[...], operands.Parts((weight,), w.dtype)
            cached = "left", left, right
            first = issue.summed([cached])
            out[...] = first + issue.summed([cached, ("left", 2 * left, right)])
        swizzling.run_scoped(scoped, tile, tile, collective_axes="wg")

    with generation.assumed("sm90"):
        launch = _one_program(family, "cached", body, spec.update(dtype=jnp.float32), interpret=False)
        program = jax.make_jaxpr(launch)(spec, spec)
    events = list(equations(program.jaxpr))
    _, use, after = [i for i, eq in enumerate(events) if eq.primitive in (gpu.wgmma_ref_p, gpu.wgmma_p)]
    rewrite = next(i for i in range(use + 1, after) if events[i].primitive is state.swap_p)
    assert any(eq.primitive is gpu.wgmma_wait_p and eq.params["n"] == 0 for eq in events[use + 1:rewrite])


def _merged(partials, combine):
    """Merge one tile's partials in the program that walks last."""
    from dew.nn.kernels.templates import mosaic_sm90

    family = mosaic_sm90.FED  # one warpgroup, no producer
    slices, block = partials.shape[0], partials.shape[1:]

    def body(partials_gmem, out_gmem, slots_gmem):
        # The interpreter walks the grid in order, so the tile's first program is its last.
        program = slices - 1 - jax.lax.axis_index("programs")

        def store(merged):
            out_gmem[...] = merged

        family.fixed_up(plgpu.load(partials_gmem.at[program], optimized=False), slots_gmem, None, program,
                        0, slices, store, combine=combine)

    out = (jax.ShapeDtypeStruct(block, jnp.float32), jax.ShapeDtypeStruct(partials.shape, jnp.float32))
    return family.kernel(body, out_type=out, grid=(slices,), grid_names=("programs",), consumers=1,
                         interpret=True, name="merged")(partials)[0]


@INTERPRETS
@pytest.mark.parametrize("slices", [2, 3, 5, 9])
@pytest.mark.parametrize("block", [(16, 8), (64, 32), (128, 64)])
def test_a_tiles_partials_merge_in_the_programs_order_whatever_their_count(block, slices):
    """Partials merged by `3 * running + partial`, which neither commutes nor associates: exactly its fold
    over the programs in order, a partial a read or several, at counts the reads do not divide."""
    def combine(running, partial):
        return 3 * running + partial

    partials = jax.random.randint(jax.random.key(4), (slices, *block), -4, 4).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(_merged(partials, combine)),
                                  functools.reduce(combine, np.asarray(partials)))


def test_a_launch_adding_into_two_refs_of_one_shape_is_refused_at_its_trace():
    """Two zeroed refs of one shape and dtype are one value to XLA, which a dynamic-slice fusion passes once
    for both (row 3180): `mosaic.checked` refuses them, and takes them stacked (`stacked.zeros`), each
    view read back apart (`stacked.read`)."""
    shapes = [(2, 3), (4,), (2, 3)]

    def written(*refs):
        for index, view in enumerate(stacked.views(refs, groups)):
            view[...] = jnp.full(view.shape, index + 1.0)

    launched = mosaic.checked(written, "probe")

    def apart():
        launched(*(jax.new_ref(jnp.zeros(shape, jnp.float32)) for shape in shapes))

    groups = stacked.groups(shapes)
    with pytest.raises(ValueError):
        jax.jit(apart).trace()

    def together():
        refs = stacked.zeros(shapes, groups, jnp.zeros(()))
        launched(*refs)
        return stacked.read(refs, groups)

    for index, (shape, array) in enumerate(zip(shapes, ahead_arm(jax.jit(together), "stacked refs")(),
                                               strict=True)):
        np.testing.assert_array_equal(array, np.full(shape, index + 1.0))


PERSISTED_TILES, PERSISTED_STEPS, PERSISTED_DEPTH = 3, 2, 64


def _padded(rows: int, family) -> int:
    """A tile's rows for a launch of `rows`: padded to the least its family's products issue."""
    return -(-rows // family.rows) * family.rows


def _persisted_products(x, w, *, family, interpret, rows: int | None = None, resident: int = 1,
                        staging: tuple[int, int] | None = None):
    """Walk padded tiles of x @ w with one consumer. Skip the middle tile and store only live rows."""
    stored = family.rows if rows is None else rows
    rows, columns = _padded(stored, family), w.shape[1]
    family = family.specialized(rows, columns)
    shape = (rows, columns)
    blocks = {'x': ((rows, PERSISTED_DEPTH), x.dtype), 'w': ((PERSISTED_DEPTH, columns), w.dtype)}

    def body(x_gmem, w_gmem, o_gmem):
        def scope(*, streams):
            def schedule(index):
                tile = index[0]
                views = {'x': (x_gmem, lambda j: (tile, j)), 'w': (w_gmem, lambda j: (j, 0))}
                return tile != 1, PERSISTED_STEPS, views, tile

            def issue(wg, tile, walk, *, active):
                del wg, tile, active
                return walk(_multiplying(family, "x", "w", interpret), None, (shape,))[1]

            def finish(wg, tile, accs, store, *, active):
                del active

                def stored_tile():
                    for first, (value,) in family.chunks(accs):
                        store(0, value, o_gmem, (tile * rows, 0, stored, first, rows))

                pl.when(wg == 0)(stored_tile)

            family.persist(streams, (PERSISTED_TILES,), schedule, issue, finish, consumers=1,
                           axis="programs", outputs=((shape, jnp.float32),), interpret=interpret,
                           accumulators=(shape,), chunks=staging)

        family.scoped(scope, streams=family.streams(blocks, 2, 1))

    out = outputs.output(jnp.float32, outputs.axis(x, 0), outputs.axis(w, 1))
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="persisted", resident=resident)(x, w)


def _product_shapes(rows, depth):
    return (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
            jax.ShapeDtypeStruct((depth, 128), jnp.bfloat16))


def _persisted_shapes(rows: int):
    return _product_shapes(PERSISTED_TILES * rows, PERSISTED_STEPS * PERSISTED_DEPTH)


def _persisted_operands(rows: int):
    """Exact integer products. The GPU tier draws on the host during prepare."""
    rng = np.random.default_rng(2)
    return tuple(rng.integers(-4, 4, spec.shape).astype(spec.dtype) for spec in _persisted_shapes(rows))


@pytest.fixture(scope="module")
def persistent_b200():
    from dew.nn.kernels.templates import mosaic_sm100

    shapes = _persisted_shapes(mosaic_sm100.RINGS.rows)
    call = functools.partial(_persisted_products, family=mosaic_sm100.RINGS, interpret=False)
    return lowered_for(call, shapes, "sm100"), shapes


def _persisted_expected(x, w, rows: int) -> np.ndarray:
    """`_persisted_products`' value: each tile's rows its product, the middle tile's zeros."""
    expected = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    expected[rows:2 * rows] = 0
    return expected


@COMPILES_ON_CPU
def test_a_kernel_derives_its_registers_and_stage_depth_on_its_target():
    """Ask a Hopper planner for an Ampere plan and conversely. Vary residency to a boundary
    at which increasing the ring depth displaces a program."""
    for chip, ambient in (("sm90", "sm80"), ("sm80", "sm90")):
        target = generation.gpu_target(chip)
        family = bundles.of(chip, jnp.bfloat16)
        assert family is not None
        one = 32 * 1024

        def operand(depth):
            return resources.Scope(program=(plgpu.SMEM((depth, 128, 128), jnp.bfloat16),))

        launch = resources.Launch(operand, consumers=1, registers=96, floor=1, most=8)
        # 164 KiB on Ampere fit four copies of a 32 KiB tile with a 1 KiB reserve each.
        # Hopper's producer can overlap seven such stages in a single 228 KiB SM.
        expected = (resources.LaunchPlan(7, 1, 7 * one) if chip == "sm90" else
                    resources.LaunchPlan(1, 4, one),)
        with generation.assumed(chip):
            assert resources.plan([launch], family, target) == expected
            over = target.multiprocessor.resident_blocks + 1
            assert resources.plan([launch], family, target, programs=over) is None
        with generation.assumed(ambient):
            assert resources.placed(lambda _, item=launch: (item,), (family,), target) == (family, expected)
            assert resources.plan([launch], family, target) == expected
            assert generation.device_generation() == ambient


@COMPILES_ON_CPU
def test_a_call_plans_each_launch_once_however_many_derivations_ask():
    """A kernel call's derivations plan each launch once however many of them ask it (a cold hybrid step's
    grouped derivations planned 11,500 launches, 7 s of its trace), the plan the same."""
    import collections

    target, family = generation.gpu_target("sm90"), bundles.of("sm90", jnp.bfloat16)
    scoped = collections.Counter()

    def operand(depth):
        scoped[depth] += 1
        return resources.Scope(program=(plgpu.SMEM((depth, 128, 128), jnp.bfloat16),))

    launch = resources.Launch(operand, consumers=1, registers=96, floor=1, most=8)
    with generation.assumed("sm90"):
        alone = resources.plan([launch], family, target)
        scoped.clear()
        thrice = tuning.one_call(lambda: [resources.plan([launch], family, target) for _ in range(3)])()
    assert alone is not None and thrice == [alone] * 3, (alone, thrice)
    assert max(scoped.values()) == 1, scoped


def test_a_kernels_outputs_stated_as_its_operands_axes_are_stated_on_its_call(persistent_b200):
    """Both the result shape and its provenance in the operands survive lowering."""
    lowered, (x, w) = persistent_b200
    assert lowered.out_info.shape == (x.shape[0], w.shape[1])
    assert [dims for _, dims in stated_outputs(lowered) if dims is not None] == [[[[[0, 0]], [[1, 1]]]]]


@INTERPRETS
@pytest.mark.parametrize("staging", [None, (32, 1), (16, 2)], ids=["default", "one buffer", "narrower"])
def test_tcgen05_tiles_walk_into_tensor_memory_and_their_epilogue_reads_it_out_in_chunks(staging):
    """tcgen05's persistent walk issuing into two accumulator turns of tensor memory, its epilogue reading
    each tile out in chunks: the default staging, one buffer, or narrower chunks double-buffered (row
    5634: a block a ring stage short). Each tile's rows exactly its product."""
    from dew.nn.kernels.templates import mosaic_sm100
    family = mosaic_sm100.RINGS
    x, w = _persisted_operands(family.rows)
    with generation.assumed("sm100"):
        got = np.asarray(_persisted_products(x, w, family=family, interpret=INTERPRETED, staging=staging))
    np.testing.assert_array_equal(got, _persisted_expected(x, w, family.rows))


@pytest.mark.parametrize("rows", [4, 8, 16, 24, 32])
@pytest.mark.parametrize("generation_name", gate_generations())
def test_a_few_rows_lower_on_every_bundle_their_device_issues(generation_name, rows):
    """A decode step's few rows lower on each bundle `bundles.layouts` composes for them (mma.sync on TMA
    rings for a B200 stating no accumulators and an RTX PRO 6000, so neither leaves Mosaic, row 4727),
    the tile padded to the bundle's least rows and storing only its own."""
    with generation.assumed(generation_name):
        families = bundles.layouts(generation_name, jnp.bfloat16, rows=rows)
    for family in families:
        persisted = functools.partial(_persisted_products, family=family, interpret=False, rows=rows)
        lowered_for(persisted, _persisted_shapes(_padded(rows, family)), generation_name)


@pytest.mark.usefixtures("persistent_b200")
def test_the_tcgen05_persistent_walk_lowers_for_a_b200():
    """The walk lowers on a B200. A union occupies its widest group beside unaliased refs."""
    wide, narrow, apart = (plgpu.TMEM((128, width), jnp.float32) for width in (128, 64, 32))
    columns = resources.tensor_memory_columns
    assert columns((plgpu.RefUnion(narrow, wide), apart)) == columns(wide) + columns(apart) == 160


@COMPILES_ON_CPU
@pytest.mark.parametrize("chip", ["sm100", "sm103"])
def test_a_single_resident_tensor_memory_pair_holds_each_role_without_a_register_drop(chip):
    """A CTA's two warpgroups fit at full allocation. Read the actual compiled input gradient."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates.gemm import tiling

    def rows(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    op = grouped_matmul.MosaicGmm()
    tile = tiling.Tiles(128, 128, 64, 6, 16, warpgroups=1, cluster=2, family="tcgen05.pair")
    with generation.assumed(chip):
        ba = op.bind(rows(12288, 12288), rows(1, 4096, 12288), jax.ShapeDtypeStruct((1,), jnp.int32),
                     out_dtype="float32", trans_rhs=True, dense=True, interpret=False)
        traces = []
        lowered = lowered_for(*op.lowering(ba, tile), chip, kept=traces)
        binary, = assembled.binaries(lowered.compile(), decoded=True)
        assert binary.uses_tmem and binary.spills == 0 and binary.registers <= op.registers(ba, tile)
        assert binary.decreased is binary.raised is None
        # One fp32 chunk per consumer thread. The load's layout hint introduces no second copy.
        counted = emission.launched_kernels(traces[0].jaxpr.jaxpr)
        assert counted
        (_, launch), = counted
        assert max(launch.live) == 64


def _relayed_products(q, k, v, *, interpret, weighed=lambda scores, side: scores * 2, side=None):
    """FlashAttention 4's relay on tcgen05: `S = q k` into tensor memory, read out by a role in tensor
    memory's layout (`Tcgen05Issuer.read`), `weighed(S, side)` (`side` a column vector,
    `native_column`) written back narrowed as `P`, and `O = P v` from tensor memory (the TS product), its
    roles waiting on `signals`. A keys-first backward's relay is the same over `k` and `qᵀ` (row 4839)."""
    from dew.nn.kernels.templates import mosaic_sm100
    family = mosaic_sm100.RINGS
    rows = q.shape[0]
    columns = v.shape[1]
    sides = () if side is None else (side,)

    def body(q_gmem, k_gmem, v_gmem, *refs):
        *side_gmem, o_gmem = refs

        def scoped(q_smem, k_smem, v_smem, o_smem, loaded, s_tmem, p_tmem, o_tmem, scored, weighed_, summed,
                   *side_smem):
            s = mosaic_sm100.Accumulator(s_tmem, (rows, k.shape[1]))
            p = mosaic_sm100.Accumulator(p_tmem, (rows, k.shape[1]), dtype=jnp.bfloat16)
            o = mosaic_sm100.Accumulator(o_tmem, (rows, columns))
            scored, weighed_, summed = (family.signals().opened(each) for each in (scored, weighed_, summed))
            first = rings.Turn.of(0, 1)

            def relay(index):
                del index
                taken = None
                for smem in side_smem:
                    plgpu.barrier_wait(loaded.at[3], phase=0)
                    taken = plgpu.load(smem, layout=family.native_column)
                plgpu.barrier_wait(scored.barriers.at[0], phase=0)
                family.write(p, weighed(family.read(s, layout=mosaic_sm100.TMEM), taken))
                weighed_.published(first)
                plgpu.barrier_wait(summed.barriers.at[0], phase=0)
                o_smem[...] = family.read(o)
                plgpu.wait_load_tmem()
                plgpu.commit_smem()
                plgpu.copy_smem_to_gmem(o_smem, o_gmem)
                plgpu.wait_smem_to_gmem(0)

            def load(index):
                if index:  # the first load warp's copies alone: one arrival each at `loaded`
                    return
                for at, (gmem, smem) in enumerate(zip((q_gmem, k_gmem, v_gmem, *side_gmem),
                                                      (q_smem, k_smem, v_smem, *side_smem), strict=True)):
                    plgpu.copy_gmem_to_smem(gmem, smem, loaded.at[at])

            def products(index):
                del index  # one product warp
                for at in range(3):
                    plgpu.barrier_wait(loaded.at[at], phase=0)
                family.products(s, q_smem, k_smem)
                scored.committed(first)
                plgpu.barrier_wait(weighed_.barriers.at[0], phase=0)
                family.products(o, p, v_smem)
                summed.committed(first)

            handoffs.Schedule((handoffs.Role("relay"), *mosaic_sm100.ISSUING)).run(relay=relay, load=load,
                                                                                mma=products)

        smem = [plgpu.SMEM(each.shape, each.dtype, transforms=swizzling.swizzle_transforms(each.dtype, 128))
                for each in (q, k, v)]
        signals = [family.signals().scratch(), family.signals(by_products=False).scratch(),
                   family.signals().scratch()]
        swizzling.run_scoped(scoped, *smem, plgpu.SMEM((rows, columns), jnp.float32),
                             plgpu.Barrier(num_barriers=3 + len(sides)),
                             family.tensor_memory((rows, k.shape[1])),
                             family.tensor_memory((rows, k.shape[1]), jnp.bfloat16),
                             family.tensor_memory((rows, columns)), *signals,
                             *(plgpu.SMEM(each.shape, each.dtype) for each in sides), collective_axes="wg")

    out = jax.ShapeDtypeStruct((rows, columns), jnp.float32)
    return _one_program(family, "relayed", body, out, interpret)(q, k, v, *sides)


def _relayed_operands():
    """Small integers, so `2 (q k) v` is exact in fp32 and its weights exact in bf16: NumPy's (a GPU tier's
    prepare computes on no device)."""
    rng = np.random.default_rng(3)
    return tuple(rng.integers(-2, 3, shape).astype(jnp.bfloat16)
                 for shape in ((128, 64), (64, 128), (128, 64)))


def _check_relay(products, operands):
    left, right, *statistics, values = (np.asarray(x, np.float32) for x in operands)
    scores = left @ right
    weights = scores - statistics[0][None, :] if statistics else 2 * scores
    np.testing.assert_array_equal(products(*operands, interpret=INTERPRETED), weights @ values)


@INTERPRETS
def test_a_role_relays_scores_through_tensor_memory_into_a_product_that_reads_them_there():
    _check_relay(_relayed_products, _relayed_operands())



def _keys_first_products(k, q_t, statistic, do, *, interpret):
    """A keys-first backward relay (row 4839): `Sᵀ = k qᵀ` into tensor memory, each query's `statistic`
    from its column, and `dV = Pᵀ dO` with `Pᵀ` read from tensor memory."""
    return _relayed_products(k, q_t, do, interpret=interpret, side=statistic,
                             weighed=lambda scores, taken: scores - taken[None, :])


def _keys_first_operands():
    """Small integers, so `(k qᵀ - statistic) dO` is exact in fp32 and `Pᵀ` exact in bf16: NumPy's."""
    rng = np.random.default_rng(5)
    k, q_t = (rng.integers(-1, 2, shape).astype(jnp.bfloat16) for shape in ((128, 64), (64, 64)))
    statistic = rng.integers(-2, 3, (64,)).astype(np.float32)
    return k, q_t, statistic, rng.integers(-2, 3, (64, 64)).astype(jnp.bfloat16)


@INTERPRETS
def test_a_keys_first_role_takes_each_querys_statistic_from_its_column_into_a_product_from_tensor_memory():
    _check_relay(_keys_first_products, _keys_first_operands())


@pytest.mark.parametrize("relay", ["scores", "keys_first"])
def test_the_relays_through_tensor_memory_lower_for_a_b200(relay):
    """Each relay, the scores' and the keys-first one, lowers for a B200 on any host, as the GPU gate runs
    it."""
    products, operands = {"scores": (_relayed_products, _relayed_operands),
                          "keys_first": (_keys_first_products, _keys_first_operands)}[relay]
    shapes = tuning.shapes(operands())
    lowered_for(functools.partial(products, interpret=False), shapes, "sm100")


def test_a_tpu_core_walks_the_persistent_tiles_interpreted():
    """The persistent walk on a TPU core (`mosaic_tpu.MXU`), each step's blocks DMA'd a step ahead into
    VMEM: each tile's rows exactly its product. On the host's CPU."""
    from dew.nn.kernels.templates import mosaic_tpu
    family = mosaic_tpu.MXU
    x, w = _persisted_operands(family.rows)
    with on_the_host():
        got = np.asarray(_persisted_products(x, w, family=family, interpret=True))
    np.testing.assert_array_equal(got, _persisted_expected(x, w, family.rows))


def test_the_tpu_persistent_walk_lowers_for_a_v5e():
    """The persistent walk on a TPU core's bundle lowers for a TPU v5e on any host, its devices abstract."""
    from dew.nn.kernels.templates import mosaic_tpu
    family = mosaic_tpu.MXU
    x, w = _persisted_shapes(family.rows)
    with on_a_v5e():
        jax.jit(functools.partial(_persisted_products, family=family, interpret=False)).trace(x, w).lower(
            lowering_platforms=("tpu",))


@COMPILES_ON_CPU
def test_a_consumer_launched_at_each_residency_its_family_admits_raises_to_the_gates_cap_spill_free():
    """Assemble every admitted residency in a single gate call and inspect each binary."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    with generation.assumed("sm90"):
        family = bundles.of("sm90", jnp.bfloat16)
        model = resources.register_model(family, 1, None, target=generation.gpu_target())
    inputs = _persisted_shapes(family.rows)
    cases = [KernelCase(f"persisted {n}", lambda n=n: (
        functools.partial(_persisted_products, family=family, interpret=False, resident=n), inputs))
        for n in range(1, model.most + 1)]
    results = compile_mosaic_kernels(cases, "sm90")
    assert not (failures := mosaic_failures(results)), failures
    for n, record in zip(range(1, model.most + 1), results, strict=True):
        cap = model.cap(n)
        for run in runs([record]):
            kernel, = run["kernels"]
            assert (kernel["raised"], kernel["cap"], kernel["spilled"]) == (cap, cap, 0), (n, kernel)
            assert kernel["registers"] <= cap


RELAYED = 64
"""A relayed product's depth and columns."""


def _matrix(rows):
    return swizzling.staged((rows, RELAYED), jnp.bfloat16, resources.widest_swizzle(jnp.bfloat16, RELAYED))


def _write_matrix(tile, output):
    rows, width = tile.shape
    stores.store_rows(tile, output, 0, 0, jnp.int32(rows), 0, rows, copy=swizzling.coalesced,
                      widest=resources.copied_rows(width, jnp.float32))


def _chained(a, b, c, *, m_warps: int, interpret: bool):
    """`(a @ b) @ c` by mma.sync on `m_warps` warps along the rows, each left operand a register value (the
    first an accumulator) relayed through a tile the consumer binds where the warps split its columns."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=m_warps)
    rows = a.shape[0]

    def body(a_gmem, b_gmem, c_gmem, out_gmem):
        def scoped(a_smem, b_smem, c_smem, relay, out_smem):
            for source, staged in ((a_gmem, a_smem), (b_gmem, b_smem), (c_gmem, c_smem)):
                swizzling.copied(source, staged)
            mosaic.synced(interpret)
            issuer = family.relaying(relay)
            first = issuer.product(plgpu.load(a_smem, optimized=False), b_smem, (rows, RELAYED))
            out = issuer.product(first.astype(jnp.bfloat16), c_smem, (rows, RELAYED))
            plgpu.store(out_smem, out, optimized=False)
            mosaic.synced(interpret)
            _write_matrix(out_smem, out_gmem)

        tile = swizzling.plain((rows, RELAYED), jnp.bfloat16)
        swizzling.run_scoped(scoped, tile, _matrix(RELAYED), _matrix(RELAYED), tile,
                             swizzling.plain((rows, RELAYED), jnp.float32))

    out = jax.ShapeDtypeStruct((rows, RELAYED), jnp.float32)
    return _one_program(family, "chained", body, out, interpret)(a, b, c)


LANDED = RELAYED

READS = ("product", "summed", "read", "accumulated", "added_into")
"""The warpgroup accumulator's read paths (`mosaic_sm90.WgmmaIssuer`): a scoped product's value, a summed
one's, a walk's accumulator read in it, the walk's results, and a value added into an accumulator."""


def _negated(a, b, *, path: str, interpret: bool):
    """`-(a @ b)` by warpgroup MMA, the accumulator read along `path` (`READS`) and negated: ptxas 12.9 folded
    an integer sign op through the MMA, storing -0.0 (row 4346; the fork emits it as a float instruction)."""
    from dew.nn.kernels.templates import mosaic_sm90

    family = mosaic_sm90.FED
    shape = (LANDED, LANDED)

    def body(a_gmem, b_gmem, out_gmem):
        def scoped(a_smem, b_smem, out_smem):
            swizzling.copied(a_gmem, a_smem)
            swizzling.copied(b_gmem, b_smem)
            if not interpret:
                # Written through registers (the generic proxy), read by warpgroup MMA (the async one).
                plgpu.commit_smem()
            mosaic.synced(interpret)
            if path == "product":
                value = family.product(a_smem, b_smem, shape)
            elif path == "summed":
                value = family.summed(shape, lambda acc: family.products(acc, a_smem, b_smem))
            else:
                def step(index, carry, accumulators):
                    del index
                    (acc,) = accumulators
                    acc = family.products(acc, a_smem, b_smem, accumulate=False)
                    if path == "read":
                        # Stored where it is read, inside the walk.
                        plgpu.store(out_smem, -family.read(acc), optimized=False)
                    elif path == "added_into":
                        acc = family.added_into(acc, jnp.zeros(shape, jnp.float32), interpret)
                    return carry, (acc,)

                walk = (rings.Loop(step, 0, 1),)
                _, (value,) = family.accumulated(walk, (), (shape,), interpret)
            if path != "read":
                plgpu.store(out_smem, -value, optimized=False)
            if not interpret:
                # Written through registers, read by the store's copy.
                plgpu.commit_smem()
            mosaic.synced(interpret)
            _write_matrix(out_smem, out_gmem)

        swizzling.run_scoped(scoped, _matrix(LANDED), _matrix(LANDED), swizzling.plain(shape, jnp.float32),
                             collective_axes="wg")

    out = jax.ShapeDtypeStruct((LANDED, LANDED), jnp.float32)
    return _one_program(family, "negated", body, out, interpret)(a, b)


def _negated_check(path, a, b, *, native):
    result = _exercise(_negated, a, b, native=native, path=path,
                       name=f"a warpgroup read's negated products: {path}")
    expected = -(np.asarray(a, np.float32) @ np.asarray(b, np.float32))
    np.testing.assert_array_equal(np.asarray(result), expected)


def every_warpgroup_read_lands_its_products_on_an_h100(path: str):
    rng = np.random.default_rng(7)
    operands = rng.integers(-2, 3, (2, LANDED, LANDED)).astype(jnp.bfloat16)
    _negated_check(path, *operands, native=True)


@INTERPRETS
@pytest.mark.parametrize("path", READS)
def test_every_warpgroup_read_path_gives_the_products_value(path):
    operands = (jax.random.randint(key, (LANDED, LANDED), -2, 3).astype(jnp.bfloat16)
                for key in jax.random.split(jax.random.key(7)))
    _negated_check(path, *operands, native=False)


def _chained_operands(rows: int):
    """Small integers whose chained products are exact in fp32, the first's (at most 128) in bf16: NumPy's."""
    rng = np.random.default_rng(5)
    return (rng.integers(-2, 3, (rows, RELAYED)).astype(jnp.bfloat16),
            *(rng.integers(-1, 2, (RELAYED, RELAYED)).astype(jnp.bfloat16) for _ in range(2)))


CHAINED = ((16, 1), (32, 2))
"""The chained products' rows and the warps along them (`_chained`): one warp, and two splitting the rows."""


@pytest.mark.parametrize(("rows", "m_warps"), CHAINED)
def test_an_accumulator_feeds_the_next_product_on_any_warp_split(rows, m_warps):
    """mma.sync's register left operands, an accumulator among them, on warps that split its columns, each
    warp's columns relayed through the bound tile: lowered for an A100 here; exact on a GPU
    (`an_accumulator_feeds_the_next_product_on_a_gpu`, in `test_gpu_gemm`'s toolkit flow)."""
    if here() != "cpu":
        pytest.skip(f"lowers for an A100 on a CPU, not on this {here()}")
    a, b, c = _chained_operands(rows)
    shapes = tuning.shapes((a, b, c))
    lowered_for(functools.partial(_chained, m_warps=m_warps, interpret=False), shapes, "sm80")


def an_accumulator_feeds_the_next_product_on_a_gpu(rows, m_warps):
    """`test_an_accumulator_feeds_the_next_product_on_any_warp_split`'s products on a GPU: exactly
    `(a @ b) @ c`, its program compiled in a tier's prepare (`ahead_arm`)."""
    a, b, c = _chained_operands(rows)
    f32 = [np.asarray(x, np.float32) for x in (a, b, c)]
    chained = ahead_arm(jax.jit(functools.partial(_chained, m_warps=m_warps, interpret=False)),
                        f"chained products: {rows} rows, {m_warps} warps")(a, b, c)
    np.testing.assert_array_equal(np.asarray(chained), (f32[0] @ f32[1]) @ f32[2])


def _bounded(a, b, c, bounds, *, family, interpret):
    """`c + a @ b` by the mma.sync `family`, bounded at each row bound `bounds` holds (`Issuer.bounded`, read
    at run time), then as `family` itself, in one trace."""
    rows, count = a.shape[0], bounds.shape[0] + 1

    def body(a_gmem, b_gmem, c_gmem, bounds_gmem, out_gmem):
        def scoped(a_smem, b_smem, *outs):
            swizzling.copied(a_gmem, a_smem)
            swizzling.copied(b_gmem, b_smem)
            mosaic.synced(interpret)
            acc = plgpu.load(c_gmem, layout=family.layout, optimized=False)
            issuers = [*(family.bounded(bounds_gmem[index]) for index in range(count - 1)), family]
            for issuer, out in zip(issuers, outs, strict=True):
                plgpu.store(out, issuer.products(acc, a_smem, b_smem), optimized=False)
            mosaic.synced(interpret)
            for index, out in enumerate(outs):
                _write_matrix(out, out_gmem.at[index])

        swizzling.run_scoped(scoped, _matrix(rows), _matrix(RELAYED),
                             *(swizzling.plain((rows, RELAYED), jnp.float32) for _ in range(count)))

    out = jax.ShapeDtypeStruct((count, rows, RELAYED), jnp.float32)
    return _one_program(family, "bounded", body, out, interpret)(a, b, c, bounds)


_BOUND_CASES = (((-1, 65), -1), ((0, 64), 65), ((1, 47), 16), ((16, 17), 47))
"""Two run-time row bounds a call reads, and the constant one its family carries."""


def _bound_operands(m_warps: int):
    """mma.sync's bounded products' family, operands and each bound's expected outputs (`_BOUND_CASES`):
    `c + a @ b` issued for the 16-row blocks before a bound, `c` kept in the rest."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=m_warps)
    rng = np.random.default_rng(9)
    a, b = (rng.integers(-2, 3, shape).astype(jnp.bfloat16) for shape in ((64, RELAYED), (RELAYED, RELAYED)))
    c = np.broadcast_to(np.arange(1, 65, dtype=np.float32)[:, None] * 0.5, (64, RELAYED)).copy()
    full = c + np.asarray(a, np.float32) @ np.asarray(b, np.float32)
    starts = np.arange(64)[:, None] // 16 * 16
    expected = [np.stack([np.where(starts < bound, full, c) for bound in (*bounds, constant)])
                for bounds, constant in _BOUND_CASES]
    return family, (a, b, c), expected


BOUND_WARPS = (1, 2, 4)
"""The warps along a bounded family's rows (`_bound_operands`)."""


def _check_bounds(m_warps, *, native):
    """Finish preparing every arm before comparing any output, including the unchanged tail."""
    family, operands, expected = _bound_operands(m_warps)
    run = _bounded if native else jax.jit(_bounded, static_argnames=("family", "interpret"))
    found = []
    with contextlib.nullcontext() if native else generation.assumed("sm80"):
        for bounds, constant in _BOUND_CASES:
            found.append(_exercise(run, *operands, np.asarray(bounds, np.int32), native=native,
                                   name=f"bounded products: {m_warps} warps at {constant}",
                                   family=family.bounded(constant)))
    for value, wanted in zip(found, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(value), wanted)
    if not native:
        shapes = tuning.shapes((*operands, np.zeros(2, np.int32)))
        lowered_for(functools.partial(run, family=family, interpret=False), shapes, "sm80")


@COMPILES_ON_CPU
@pytest.mark.parametrize("m_warps", BOUND_WARPS)
def test_mma_sync_products_within_a_row_bound_keep_the_accumulator_past_it(m_warps):
    _check_bounds(m_warps, native=False)


def mma_sync_products_within_a_row_bound_on_a_gpu(m_warps):
    _check_bounds(m_warps, native=True)


CODES = (64, 64)
"""A quantized stage's rows and depth."""


def _converted(codes, scale, *, generation_name: str, interpret, scaled: bool = True):
    """`codes` (int8 or e4m3) converted into a bf16 tile through the generation's family's `converted`, each
    row scaled by `scale`, and copied out."""

    family = bundles.of(generation_name, jnp.bfloat16)

    def body(codes_gmem, scale_gmem, out_gmem):
        def scoped(codes_smem, into):
            swizzling.copied(codes_gmem, codes_smem)
            mosaic.synced(interpret is not False)
            row_scale = scale_gmem[...] if interpret is not False else family.rows_of(scale_gmem)
            family.converted(codes_smem, into, interpret is not False,
                             row_scale=row_scale if scaled else None)
            mosaic.synced(interpret is not False)
            stores.store_rows(into, out_gmem, 0, 0, jnp.int32(CODES[0]), 0, CODES[0],
                              copy=swizzling.coalesced, widest=resources.copied_rows(CODES[1], jnp.bfloat16))

        # Scoped as the family scopes a program's allocations (`Family.program_scoped`: across its thread
        # axis where its kernel runs on one).
        family.program_scoped(lambda *refs, streams: scoped(*refs), swizzling.plain(CODES, codes.dtype),
                              swizzling.plain(CODES, jnp.bfloat16), streams={})

    out = jax.ShapeDtypeStruct(CODES, jnp.bfloat16)
    return _one_program(family, "converted", body, out, interpret)(codes, scale)


def _interpreted_and_compiled(generation_name, name, kernel, operands, expected, **settings):
    """Check the exact value, then the device program through ptxas, including its spill gate."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    call = functools.partial(kernel, generation_name=generation_name, **settings)
    with generation.assumed(generation_name):
        got = call(*operands, interpret=INTERPRETED)
    np.testing.assert_array_equal(np.asarray(got, np.float32), expected)
    compiled = functools.partial(call, interpret=False)
    case = KernelCase(name, lambda: (compiled, tuning.shapes(operands)))
    failures = mosaic_failures(compile_mosaic_kernels([case], generation_name))
    assert not failures, "\n".join(failures)


QUANTIZED = (jnp.int8, jnp.float8_e4m3fn)


def _quantized(dtype, scaled: bool):
    """Integer codes and powers of two make each conversion exact in bf16."""
    rng = np.random.default_rng(6)
    codes = rng.integers(-8, 8, CODES).astype(dtype)
    scale = np.ldexp(np.ones(CODES[0], np.float32), rng.integers(-3, 4, CODES[0]))
    return (codes, scale), np.asarray(codes, np.float32) * (scale[:, None] if scaled else 1)


@COMPILES_ON_CPU
@pytest.mark.parametrize("scaled", [True, False], ids=["scaled", "unscaled"])
@pytest.mark.parametrize("dtype", QUANTIZED)
@pytest.mark.parametrize("generation_name", gate_generations())
def test_a_quantized_stage_converts_into_the_tile_its_products_read(generation_name, dtype, scaled):
    _interpreted_and_compiled(generation_name, "converted", _converted, *_quantized(dtype, scaled),
                              scaled=scaled)


def a_quantized_stage_converts_natively(generation_name, dtype, scaled):
    if here() != generation_name:
        pytest.skip(f"converts natively on a {generation_name} GPU, not on this {here()}")
    args, expected = _quantized(dtype, scaled)
    got = _exercise(_converted, *args, native=True, name=f"a {jnp.dtype(dtype).name} stage: scaled {scaled}",
                    generation_name=generation_name, scaled=scaled)
    np.testing.assert_array_equal(np.asarray(got, np.float32), expected)

CHUNK_DEPTH = 64


def _chunk_shapes(steps):
    return _product_shapes(64, steps * CHUNK_DEPTH)


def _chunk_operands(steps, seed):
    keys = jax.random.split(jax.random.key(seed))
    return tuple(jax.random.randint(key, spec.shape, -4, 4).astype(spec.dtype)
                 for key, spec in zip(keys, _chunk_shapes(steps), strict=True))


def _chunk_products(x, w, *, interpret, groups, issue=None, parts=1, scratch=(), keep=False, after=None):
    """Run tcgen05's shared product loop. Keep sums across steps, read single products immediately,
    or stage several independent groups in one step and retire them together; `after(family, sums)` on the
    kept sums after each step's products."""
    from dew.nn.kernels.templates import mosaic_sm100

    family = mosaic_sm100.CHUNKS
    rows, columns = shape = family.rows, w.shape[1]
    steps = 1 if issue else x.shape[1] // CHUNK_DEPTH
    blocks = {f"x{i}": ((rows, CHUNK_DEPTH), x.dtype) for i in range(parts)}
    blocks.update({f"w{i}": ((CHUNK_DEPTH, columns), w.dtype) for i in range(parts)})
    staging = ((CHUNK_DEPTH, x.dtype),)
    if issue:
        products = (1, (), (), (), (), (columns,) * groups)
        name = issue.__name__
    else:
        products = (1, (), staging, (), (columns, columns)) if keep else (1, (columns,), staging)
        name = "chunks_kept" if keep else "chunks_left"

    def body(left, right, *out):
        views = {f"x{i}": (left, lambda j, i=i: (0, i if issue else j)) for i in range(parts)}
        views.update({f"w{i}": (right, lambda j, i=i: (i if issue else j, 0)) for i in range(parts)})

        def scope(*tiles, streams):
            opened = family.opened(streams)

            def step(index, slots, carry, accumulators):
                if issue:
                    slots.acquire_all()
                    readers = issue(family, shape, slots, *tiles)
                    return tuple(read() for read in readers), accumulators
                held, rhs = family.tile_of(slots["x0"]), slots["w0"]
                if keep:
                    sums = (family.register_products(accumulators[0], (held,), rhs),
                            family.register_products(accumulators[1], (held * 2,), rhs))
                    if after is not None:
                        after(family, sums)
                    return carry, sums
                out[0][...] = family.product(slots["x0"], rhs, shape)
                out[1][...] = family.registers_product(held, rhs)
                out[2][...] = family.register_products(jnp.ones(shape, jnp.float32), (held,), rhs)
                return carry, accumulators

            def walked(wg):
                initial = tuple(family.zeros(shape) + n for n in (3., 5.)) if keep else None
                carry = (family.zeros(shape),) * groups if issue else None
                found, sums = family.walk(opened, ((step, 0, steps),), carry, (shape,) * 2 if keep else (),
                                          interpret, initial=initial)
                if keep or issue:
                    for ref, value in zip(out, sums if keep else found, strict=True):
                        ref[...] = value

            family.scheduled(1, walked, lambda: family.stream(opened, views, 0, steps))

        family.scoped(scope, *scratch, streams=family.streams(blocks, 2, 1), products=products)

    outputs = (jax.ShapeDtypeStruct(shape, jnp.float32),) * groups
    return _one_program(family, name, body, outputs, interpret)(x, w)


def _summed_together(x, w, *, interpret, awaiting: bool = False):
    def chunks_together(family, shape, slots):
        pairs = (("x0", "w0"), ("x1", "w1"), ("x0", "w1"))
        issues = [lambda acc, a=a, b=b: family.products(acc, slots[a], slots[b]) for a, b in pairs]
        if awaiting:
            issues[-1] = lambda acc: family.added_into(family.products(acc, slots["x0"], slots["w1"]),
                                                       jnp.zeros(shape, jnp.float32), interpret=False)
        return family.summed_together((shape,) * len(issues), tuple(issues))

    return _chunk_products(x, w, interpret=interpret, parts=2, groups=3, issue=chunks_together)


@INTERPRETS
def test_groups_summed_together_in_tcgen05s_tensor_memory_are_each_its_own_sum():
    """Interpreted: on tcgen05's chunks, three groups of one width summed together (`summed_together`: each
    its own accumulator, one commit and one wait for all) are exactly each group's product, none another's."""
    x, w = _chunk_operands(2, 5)
    first, second, crossed = (np.asarray(out) for out in _summed_together(x, w, interpret=INTERPRETED))
    x32, w32 = np.asarray(x, np.float32), np.asarray(w, np.float32)
    np.testing.assert_array_equal(first, x32[:, :CHUNK_DEPTH] @ w32[:CHUNK_DEPTH])
    np.testing.assert_array_equal(second, x32[:, CHUNK_DEPTH:] @ w32[CHUNK_DEPTH:])
    np.testing.assert_array_equal(crossed, x32[:, :CHUNK_DEPTH] @ w32[CHUNK_DEPTH:])


def _chunk_events(run, parts, **options):
    with generation.assumed("sm100"):
        traced = jax.make_jaxpr(functools.partial(run, interpret=False, **options))(*_chunk_shapes(parts))
    names = []
    for equation in equations(traced.jaxpr):
        op = equation.primitive.name
        if op in ("tcgen05_mma", "tcgen05_commit_arrive", "barrier_wait"):
            names.append(op)
        elif op == "swap" and getattr(equation.invars[0].aval, "memory_space", None) == plgpu.SMEM:
            names.append("staged")
    return names


def test_groups_summed_together_on_tcgen05_issue_every_product_before_one_commit_and_wait():
    """Issue every product before the groups' single commit and wait."""
    order = [op for op in _chunk_events(_summed_together, 2) if op != "staged"]
    first = order.index("tcgen05_mma")
    issued = [index for index, name in enumerate(order) if name == "tcgen05_mma"]
    assert len(issued) == 3 and issued == list(range(first, first + 3)), order
    assert order[first + 3:first + 5] == ["tcgen05_commit_arrive", "barrier_wait"], order


def _staged_together(x, w, *, interpret, shared: bool):
    """Stage the two register left operands in one tile or separate tiles (row 6527)."""
    from dew.nn.kernels.templates import operands

    def staged_together(family, shape, slots, staging, other):
        held = family.tile_of(slots["x0"])
        right = operands.Parts((slots["w0"],), jnp.bfloat16)
        issuer = operands.Issuer(_Call(family, interpret),
                                 {"left": (staging,), "twice": (staging if shared else other,)})
        return issuer.summed_together([[("left", held, right)], [("twice", held * 2, right)]])

    tile = plgpu.SMEM((x.shape[0], CHUNK_DEPTH), jnp.bfloat16)
    return _chunk_products(x, w, interpret=interpret, groups=2, issue=staged_together, scratch=(tile, tile))


@pytest.mark.parametrize("shared", [True, False], ids=["one tile", "a tile each"])
def test_groups_summed_together_stage_no_operand_into_a_tile_a_product_in_flight_reads(shared):
    """No staging stands between a summed-together product's issue and the wait retiring it: a tcgen05
    product reads its operands until its commit's barrier, so a group staged while another's is in flight
    overwrites that operand."""
    order = _chunk_events(_staged_together, 1, shared=shared)
    assert order.count("tcgen05_mma") == 2 and order.count("staged") >= 2, order
    in_flight = False
    for event in order:
        assert not (in_flight and event == "staged"), order
        in_flight = (in_flight or event == "tcgen05_mma") and event != "barrier_wait"


@pytest.mark.gpu(reason="a tcgen05 product's late operand read is the device's alone")
@pytest.mark.generations("sm100")
@pytest.mark.skipif(generation.device_generation() != "sm100",
                    reason="a tcgen05 product's late operand read is a B200's alone")
@pytest.mark.parametrize("shared", [True, False], ids=["one tile", "a tile each"])
def test_groups_summed_together_from_staged_operands_are_each_its_own_sum(shared):
    """On a B200, staged groups summed together are each exactly their own sum, `x @ w` and `2 x @ w` (row
    6527: a group staged while another's product still read the tile gave it the second's operand). The
    interpreter runs a product as it issues, so only the device's run can tell."""
    x = jax.random.randint(jax.random.key(11), (64, CHUNK_DEPTH), -4, 4).astype(jnp.bfloat16)
    w = jax.random.randint(jax.random.key(12), (CHUNK_DEPTH, 128), -4, 4).astype(jnp.bfloat16)
    with generation.assumed("sm100"):
        first, twice = (np.asarray(out) for out in _staged_together(x, w, interpret=False, shared=shared))
    product = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    np.testing.assert_array_equal(first, product)
    np.testing.assert_array_equal(twice, 2 * product)


def test_a_group_summed_together_that_awaits_its_own_products_is_refused():
    """A group summed together whose issue awaits its own products (`added_into`) is refused as it traces:
    its wait would leave the groups' one commit behind nothing pending (row 5671)."""
    with pytest.raises(ValueError):
        _chunk_events(_summed_together, 2, awaiting=True)


@INTERPRETS
def test_a_walks_sums_kept_in_tcgen05s_tensor_memory_are_its_products_onto_its_initial_value():
    """Two sums kept in tcgen05's tensor memory across a walk (`Issuer.accumulated`), none read before its
    end, are exactly each initial value plus its products."""
    x, w = _chunk_operands(3, 4)
    sums, twice = map(np.asarray, _chunk_products(x, w, groups=2, interpret=INTERPRETED, keep=True))
    product_ = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    np.testing.assert_array_equal(sums, 3 + product_)
    np.testing.assert_array_equal(twice, 5 + 2 * product_)


@INTERPRETS
def test_a_walks_sums_kept_in_tcgen05s_chunks_take_a_factor_in_place():
    """tcgen05's chunks rescale a walk's sums kept in their tensor memory in place (`update`): one sum's block
    of 32 columns doubled after each step's products, the rest of it and the other sum as they lie, exactly
    (the recurrence's states walk, its decay a step's factor); and only chunks rescaling their kept sums
    (`CHUNKS_RESCALED`) join the correction warpgroup, at one consumer whose tensor memory already holds its
    multiprocessor to one CTA: attention's chunks, two consumers or a small allocation none; where they do,
    their program's scratch holds its hand-off of each step's factors, a row of the sums' each, in its
    shared memory (`factors`)."""
    from dew.nn.kernels.templates import corrections, mosaic_sm100

    def doubled(family, sums):
        family.update(sums[0], lambda value: value * 2, first=32, columns=32)

    x, w = _chunk_operands(3, 4)
    sums, twice = map(np.asarray, _chunk_products(x, w, groups=2, interpret=INTERPRETED, keep=True,
                                                   after=doubled))
    x32, w32 = np.asarray(x, np.float32), np.asarray(w, np.float32)
    product_ = x32 @ w32
    # Each step's products added, then the block doubled: its initial value and each step's product doubled
    # as many times as steps follow it, and once more.
    expected = 3 + product_
    block = np.full((x.shape[0], 32), 3.0, np.float32)
    for step in range(3):
        depth = slice(step * CHUNK_DEPTH, (step + 1) * CHUNK_DEPTH)
        block = 2 * (block + (x32[:, depth] @ w32[depth])[:, 32:64])
    expected[:, 32:64] = block
    np.testing.assert_array_equal(sums, expected)
    np.testing.assert_array_equal(twice, 5 + 2 * product_)
    with generation.assumed("sm100"):
        limit = generation.gpu_target().tmem_columns
        joined = [corrections.joined(family, consumers, columns, limit)
                  for family, consumers, columns in ((mosaic_sm100.CHUNKS_RESCALED, 1, limit // 2 + 1),
                                                     (mosaic_sm100.CHUNKS, 1, limit // 2 + 1),
                                                     (mosaic_sm100.CHUNKS_RESCALED, 2, limit),
                                                     (mosaic_sm100.CHUNKS_RESCALED, 1, 32))]
        planned = [(family.product_scratch(consumers, (64,), sums=(256, 256)), family)
                   for family, consumers in ((mosaic_sm100.CHUNKS_RESCALED, 1), (mosaic_sm100.CHUNKS, 1),
                                             (mosaic_sm100.CHUNKS_RESCALED, 2))]
    assert joined == [((corrections.CORRECTION, 1),), (), (), ()], joined
    held = [(scratch["factors"][0].shape, all(any(each is buffer for buffer in family.product_shared(scratch))
                                              for each in scratch["factors"]))
            for scratch, family in planned if "factors" in scratch]
    assert held == [((2, 128), True)], held
    # As a B200 lowers it: the tile read in the WGMMA layout, its pieces joined and stored back; and the whole
    # tile rescaled at once, as `corrections.rescaled` takes a chunks family's (no zero-sized piece beside).
    def halved(family, sums):
        corrections.rescaled(family, sums[1], lambda value: value / 2)

    for after in (doubled, halved):
        lowered_for(functools.partial(_chunk_products, groups=2, keep=True, after=after, interpret=False),
                    tuning.shapes((x, w)), "sm100")


@INTERPRETS
def test_a_register_left_product_on_tcgen05s_chunks_is_its_shared_memory_product():
    """On tcgen05's chunks, which take no register left operand, a register value staged into the issuer's
    tile gives exactly its shared-memory product, alone and into a carried sum."""
    x, w = _chunk_operands(1, 3)
    ss, staged, carried = map(np.asarray, _chunk_products(x, w, groups=3, interpret=INTERPRETED))
    expected = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    np.testing.assert_array_equal(ss, expected)
    np.testing.assert_array_equal(staged, expected)
    np.testing.assert_array_equal(carried, expected + 1)


@pytest.mark.parametrize("shift", [0, 5, -7])
def test_a_row_shift_takes_each_row_from_its_groups_row_shift_up(shift):
    """`Issuer.row_shifted` within groups of 16: each row whose source lies in its group holds that row,
    the rest masked. On the host's CPU."""

    tile = np.arange(64 * 32, dtype=np.float32).reshape(64, 32)
    family = bundles.of("sm90", jnp.bfloat16)
    with on_the_host():
        out = np.asarray(family.row_shifted(tile, np.int32(shift), period=16, interpret=True))
    rows = np.arange(64)
    kept = (rows % 16 - shift >= 0) & (rows % 16 - shift < 16)
    np.testing.assert_array_equal(out[kept], tile[rows[kept] - shift])


@pytest.mark.gpu(reason="compiles a launch under each lowering semantics and runs it on this GPU")
@pytest.mark.generations("sm90", "sm100")
@pytest.mark.skipif(not here().startswith("sm") or not targets.architecture(here()).tma,
                    reason="copies its tiles out by TMA, which a GPU before Hopper has none of (row 10697: "
                           "an A100's compile of it aborted its file's process)")
@pytest.mark.parametrize("semantics", [plgpu.LoweringSemantics.Lane, plgpu.LoweringSemantics.Warpgroup],
                         ids=["lane", "warpgroup"])
def test_a_launch_runs_a_flags_branch_and_its_negations_branch_each_alone(semantics):
    """`pl.when(flag)` and `pl.when(~flag)` each run alone under either lowering semantics: post102's
    warpgroup lowering negated a boolean through ~int(x), true either way, so a persistent kernel ran its
    inactive tiles' branch beside every active one (seen only as a spill)."""
    def body(out_gmem):
        program = jax.lax.axis_index("program")

        @functools.partial(pl.run_scoped, staged=plgpu.SMEM((128,), jnp.int32))
        def _(staged):
            active = program > 0

            @pl.when(active)
            def _():
                staged[...] = jnp.full(staged.shape, 1, jnp.int32)

            @pl.when(~active)
            def _():
                staged[...] = jnp.full(staged.shape, 2, jnp.int32)

            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(staged, out_gmem.at[pl.ds(program * 128, 128)])
            plgpu.wait_smem_to_gmem(0)

    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((256,), jnp.int32), grid=(2,),
                          grid_names=("program",),
                          compiler_params=plgpu.CompilerParams(lowering_semantics=semantics))
    out = ahead_arm(jax.jit(launch), f"a flag's branches: {semantics.name}")()
    np.testing.assert_array_equal(np.asarray(out), np.repeat(np.asarray([2, 1], np.int32), 128))


@pytest.mark.gpu(reason="a warp's lanes hold values of their own only on the device")
def test_a_uniform_read_gives_each_lane_its_warps_lane_zero_value():
    """`across.uniform` gives every lane its warp's lane 0's value by one shuffle; the control reads each
    lane's own, both in one kernel."""
    from jax.experimental.mosaic.gpu import fragmented_array, utils
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith, vector

    scalar, lanes = plgpu.Layout.WG_SPLAT(()), plgpu.Layout.WG_STRIDED((128,), vec_size=1)

    def own(ctx):
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        thread = arith.remui(utils.thread_idx(), utils.c(128, i32))
        value = arith.addi(thread, utils.c(7, i32))
        return fragmented_array.FragmentedArray.splat(value, (), is_signed=True)

    def spread(ctx, value):
        # Each thread's register at its own index.
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        held = vector.broadcast(ir.VectorType.get((1,), i32), value.registers.item())
        return fragmented_array.FragmentedArray(
            _registers=np.asarray([held], dtype=object),
            _layout=fragmented_array.WGStridedFragLayout((128,), 1), _is_signed=True)

    def body(uniform_gmem, own_gmem):
        held = plgpu.inline_mgpu(
            return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.int32), layout=scalar))(own)()
        each = plgpu.ShapeDtypeStruct((128,), jnp.dtype(jnp.int32), layout=lanes)
        for out_gmem, read_value in ((uniform_gmem, across.uniform(held)), (own_gmem, held)):
            out_gmem[...] = plgpu.inline_mgpu(arg_types=(scalar,), return_type=each)(spread)(read_value)

    row = jax.ShapeDtypeStruct((128,), jnp.int32)
    kernel = jax.jit(plgpu.kernel(body, out_type=(row, row), grid=(1,), grid_names=("programs",)))
    uniform, each_own = ahead_arm(kernel, "uniform read")()
    threads = np.arange(128, dtype=np.int32)
    np.testing.assert_array_equal(np.asarray(uniform), threads // 32 * 32 + 7)
    np.testing.assert_array_equal(np.asarray(each_own), threads + 7)


ONCE_WALKS = [pytest.param(bundle, variant, marks=() if bundle == "mxu" else INTERPRETS,
                           id=f"{bundle}-{variant}")
              for variant in ("once", "prologue", "all_once") for bundle in ("wgmma", "fed", "mxu")
              if (bundle, variant) != ("mxu", "prologue")]
"""The ways a family walks a once stream (beside a ring, by a consumer-fed bundle's loader, a TPU core's
fold), by the walk reading it: alone, beside a prologue (a GPU's alone), and with every operand once."""


def _adding_loaded(step):
    """`step` adding its walk's prologue value (`loaded`, `Walk.prologue`'s) to the walk's carry beside its
    products."""
    def added(index, slots, carry, accumulators, *, loaded):
        carry, accumulators = step(index, slots, carry, accumulators)
        return carry + loaded.astype(jnp.float32), accumulators

    return added


def _walked_once(x, w, *, family, interpret, all_once=False, prologue=False):
    """`x[:, :PERSISTED_DEPTH] @` the sum of `w`'s step blocks through one walk on `family`'s roles, `x`'s
    block a once stream (`Walk.once`) read by every step beside `w`'s ringed blocks. `all_once`, `w`'s
    first block once too and no ring rotated. `prologue`, the prologue reads `w`'s first row from global
    memory and each step adds it to the carry."""
    rows, columns = family.rows, w.shape[1]
    family = family.specialized(rows, columns)
    shape = (rows, columns)

    from jax.experimental.pallas import tpu as pltpu

    from dew.nn.kernels.templates import mosaic_tpu

    # A TPU core's program writes an output in HBM by a copy from VMEM, a GPU's in place.
    staging = [pltpu.VMEM(shape, jnp.float32)] if isinstance(family, mosaic_tpu.VmemRings) else []

    def body(x_gmem, w_gmem, o_gmem):
        def scope(*staged, streams):
            def read(carry, sums):
                out = staged[0] if staged else o_gmem
                for first, (value,) in family.chunks(sums):
                    if prologue:
                        value = value + carry[None, first:first + value.shape[1]]
                    out[:, pl.ds(first, value.shape[1])] = value
                if staged:
                    pltpu.sync_copy(out, o_gmem)

            once = {'x': (x_gmem, lambda j: (0, j))}
            views = {'w': (w_gmem, lambda j: (j, 0))}
            if all_once:
                once, views = {**once, **views}, {}
            step = _multiplying(family, 'x', 'w', interpret)
            if prologue:
                step = _adding_loaded(step)

            walk = mosaic.Walk(views, step, steps=PERSISTED_STEPS, sums=(shape,), read=read, once=once,
                               carry=jnp.zeros((columns,), jnp.float32) if prologue else (),
                               prologue=(lambda: w_gmem[0]) if prologue else None)
            family.run(streams["walked"], walk, interpret, once=streams["once"])

        ringed, held = {'w': ((PERSISTED_DEPTH, columns), w.dtype)}, {'x': ((rows, PERSISTED_DEPTH), x.dtype)}
        if all_once:
            ringed, held = {}, {**held, **ringed}
        family.scoped(scope, *staging, streams={"walked": family.streams(ringed, 2, 1),
                                                "once": family.streams(held, 1, 1)})

    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    return _one_program(family, "walked_once", body, out, interpret)(x, w)


@pytest.mark.parametrize("bundle", ["wgmma", "fed"])
def test_a_walks_prologue_loads_before_it_waits_on_its_once_streams(bundle):
    """A prologue's global reads precede the consumer's first barrier wait, so they are in flight beside the
    streams' (row 6657), on warpgroup MMA's and its consumer-fed bundle's roles."""
    from dew.nn.kernels.templates import mosaic_sm90

    family = {"wgmma": mosaic_sm90.WGMMA, "fed": mosaic_sm90.FED}[bundle]
    x, w = _persisted_operands(family.rows)
    x = x[:family.rows]
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(lambda x, w: _walked_once(x, w, family=family, interpret=False,
                                                          prologue=True))(x, w)
    order = [equation.primitive.name for equation in equations(traced.jaxpr)
             if equation.primitive.name == "barrier_wait"
             or (equation.primitive.name == "get"
                 and getattr(equation.invars[0].aval, "memory_space", None) == plgpu.GMEM)]
    assert "get" in order and order.index("get") < order.index("barrier_wait"), order


@pytest.mark.parametrize(("bundle", "variant"), ONCE_WALKS)
def test_a_walks_once_streams_are_read_by_every_step(bundle, variant):
    """Every step multiplies by the block held once, following its changing index map.
    The prologue contributes to every row. An all-once walk rotates no ring."""
    family, target, interpret = _once_bundle(bundle)
    x, w = _persisted_operands(family.rows)
    x = x[:family.rows]
    with generation.assumed(target), on_the_host():
        got = np.asarray(_walked_once(x, w, family=family, interpret=interpret,
                                      prologue=variant == "prologue", all_once=variant == "all_once"))
    left, right = np.asarray(x, np.float32)[:, :PERSISTED_DEPTH], np.asarray(w, np.float32)
    if variant == "all_once":
        expected = PERSISTED_STEPS * (left @ right[:PERSISTED_DEPTH])
    else:
        expected = left @ right.reshape(PERSISTED_STEPS, PERSISTED_DEPTH, -1).sum(axis=0)
    if variant == "prologue":
        expected = expected + PERSISTED_STEPS * right[0]
    np.testing.assert_array_equal(got, expected)


def _once_bundle(bundle: str):
    """`bundle`'s family, the target it is assumed on, and how its kernel is interpreted: a GPU family's by
    Mosaic GPU's interpreter, a TPU core's by Pallas's."""
    from dew.nn.kernels.templates import mosaic_sm90, mosaic_tpu
    if bundle == "mxu":
        return mosaic_tpu.MXU, "v5e", True
    return {"wgmma": mosaic_sm90.WGMMA, "fed": mosaic_sm90.FED}[bundle], "sm90", INTERPRETED


@INTERPRETS
def test_a_cp_async_walk_refuses_a_once_stream():
    """mma.sync's walk refuses a once stream (`CpAsync.folded`): its pipeline would allocate a slot a stage
    where the plan counts one, overflowing an A100's shared memory at a depth the plan accepts."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))
    x, w = _persisted_operands(family.rows)
    with generation.assumed("sm80"), pytest.raises(NotImplementedError):
        _walked_once(x[:family.rows], w, family=family, interpret=INTERPRETED)


def _released_walk(x, w, *, interpret: bool, branched: str | None = None):
    """`x @ w` summed over mma.sync's one-slot walk, each step releasing both streams past its product
    (`rings.ReleasedSlots`), then its sums doubled (`jnp.sin` of zero a mark no other work makes);
    `branched`, one release under a branch of its own."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))
    rows, columns = family.rows, w.shape[1]
    shape = (rows, columns)

    def step(index, slots, carry, accumulators):
        (acc,) = accumulators
        acc = family.products(acc, slots['x'], slots['w'])
        for name in ('x', 'w'):
            if name == branched:
                jax.lax.cond(index > 0, functools.partial(slots.release, name), lambda: None)
            else:
                slots.release(name)
        return carry, (acc + acc + jnp.sin(jnp.zeros_like(acc)),)

    def body(x_gmem, w_gmem, o_gmem):
        def scope(*, streams):
            def read(carry, sums):
                del carry
                for first, (value,) in family.chunks(sums):
                    o_gmem[:, pl.ds(first, value.shape[1])] = value

            views = {'x': (x_gmem, lambda j: (0, j)), 'w': (w_gmem, lambda j: (j, 0))}
            family.run(streams, mosaic.Walk(views, step, steps=PERSISTED_STEPS, sums=(shape,), read=read),
                       interpret)

        family.scoped(scope, streams=family.streams({'x': ((rows, PERSISTED_DEPTH), x.dtype),
                                                     'w': ((PERSISTED_DEPTH, columns), w.dtype)}, 1, 1))

    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    return _one_program(family, "released_walk", body, out, interpret)(x, w)


@INTERPRETS
def test_a_one_slot_walk_whose_steps_release_every_stream_sums_each_step_once():
    """mma.sync's one-slot walk refilling as its step releases its last stream: each step's product read
    before the refill, every block once, the sums exact."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))
    x, w = _persisted_operands(family.rows)
    x = x[:family.rows]
    with generation.assumed("sm80"), on_the_host():
        got = np.asarray(_released_walk(x, w, interpret=INTERPRETED))
    lhs, rhs = np.asarray(x, np.float32), np.asarray(w, np.float32)
    expected = np.zeros((family.rows, w.shape[1]), np.float32)
    for index in range(PERSISTED_STEPS):
        block = slice(index * PERSISTED_DEPTH, (index + 1) * PERSISTED_DEPTH)
        expected = 2 * (expected + lhs[:, block] @ rhs[block])
    np.testing.assert_array_equal(got, expected)


def test_a_one_slot_walks_next_copies_run_under_the_work_past_its_steps_last_release():
    """The next step's copies issue at the release, before the step's later work, not past its whole body
    (row 15721: an A100's attention backward waited its copies out after its dQ)."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))
    x, w = _persisted_operands(family.rows)
    x = x[:family.rows]
    with generation.assumed("sm80"):
        traced = jax.make_jaxpr(lambda x, w: _released_walk(x, w, interpret=False))(x, w)
    order = [name for equation in equations(traced.jaxpr)
             if (name := equation.primitive.name) in ("copy_gmem_to_smem", "sin")]
    # The prologue's copies of the first step, then each step's refill before its mark.
    assert order[2:4] == ["copy_gmem_to_smem"] * 2 and "sin" in order[4:], order


@INTERPRETS
@pytest.mark.parametrize("branched", ["x", "w"])
def test_a_one_slot_walk_refuses_a_release_under_a_branch(branched):
    """A release under a branch of its own is refused (`rings.ReleasedSlots`): the refill would follow the
    paths skipping it, reading the next trip's block or a slot no copy filled."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16))
    x, w = _persisted_operands(family.rows)
    with generation.assumed("sm80"), on_the_host(), pytest.raises(ValueError):
        _released_walk(x[:family.rows], w, interpret=INTERPRETED, branched=branched)


def test_a_values_parts_sum_back_to_it_exactly_fp32s_largest_among_them():
    """An fp32 value's three bf16 parts (`product.formed`) sum back exactly (`product.whole`), fp32's largest
    and past bf16's largest by `2^120 - 2^111` among them, whose leading two parts would reach infinity
    summed first (rows 6842, 6866)."""
    largest = float(np.finfo(np.float32).max)
    past = 2.0**128 - 2.0**111
    x = np.asarray([largest, past, -largest, -past, 1.0 + 2.0**-23], np.float32)
    got = ahead_arm(jax.jit(lambda v: product.whole(product.formed(v, 3))), "values parts exact")(x)
    np.testing.assert_array_equal(np.asarray(got), x)


STAGED = (8, 32, 3)
"""A staged output's tile: its rows, a chunk buffer's columns, and its chunks (two buffers)."""


def _staged_launch(waits: tuple[int, ...], stored: tuple[int, ...] = (STAGED[0],) * 2,
                   staging: Callable = stores.staged_chunks, **launch):
    """A kernel storing tiles in turn through two chunk buffers, chunk c in buffer c % 2, at `waits`
    (`stores.staged_chunks`, or the unguarded `stores.staged`), tile t storing `stored[t]` rows."""
    rows, width, _ = STAGED
    chunks = len(waits)

    def body(out_gmem):
        def scoped(smem):
            for tile, count in enumerate(stored):
                value = jax.lax.broadcasted_iota(jnp.float32, (rows, chunks * width), 1) + 1000.0 * tile
                staging(smem, value, out_gmem, (tile * rows, 0, jnp.int32(count), 0, rows, rows), waits=waits)
            plgpu.wait_smem_to_gmem(0)

        swizzling.run_scoped(scoped, plgpu.SMEM((2, rows, width), jnp.float32))

    out = jax.ShapeDtypeStruct((len(stored) * rows, chunks * width), jnp.float32)
    return plgpu.kernel(body, out_type=out, **launch)


@pytest.mark.parametrize("loosened", [None, 0, 2], ids=["derived", "first-chunk", "third-chunk"])
def test_a_staged_chunks_buffer_is_rewritten_once_its_last_store_has_read_it(loosened):
    """At the derived waits (`stores.buffer_waits`) the interpreter's race detection finds every buffer
    rewritten only after its last TMA store read it; a wait allowing one group more at a tile's first or
    third chunk rewrites a buffer a store still reads, which it names. On the host's CPU."""
    from jax._src.pallas.mosaic_gpu.interpret.interpret_pallas_call import reset_gpu_interpret_mode_state

    rows, width, chunks = STAGED
    waits = list(stores.buffer_waits(chunks, 2))
    assert waits == [0, 2, 1]
    if loosened is not None:
        waits[loosened] += 1
    kernel = _staged_launch(tuple(waits), interpret=plgpu.InterpretGPUParams(detect_races=True))
    with on_the_host():
        if loosened is None:
            tiles = 1000.0 * np.repeat([0, 1], rows)[:, None]
            columns = np.arange(chunks * width, dtype=np.float32)
            np.testing.assert_array_equal(np.asarray(kernel()), columns + tiles)
            return
        try:
            with pytest.raises(jax.errors.JaxRuntimeError):
                kernel()
        finally:
            reset_gpu_interpret_mode_state()


SKIPPED = (STAGED[0], 0, STAGED[0])
"""Three tiles' stored rows, the second's share storing none (a ragged last tile's second consumer's)."""

SKIPPED_WAITS = stores.buffer_waits(2, 2)
"""`SKIPPED`'s waits, one group in flight before each tile, so a zero-row share staged anyway writes a buffer
another tile's store may still read."""


def test_a_share_storing_no_rows_stages_no_chunk_between_stored_tiles():
    """Skipping a zero-row share leaves the neighboring tiles' stores intact."""
    rows, width, _ = STAGED
    chunks = len(SKIPPED_WAITS)
    assert SKIPPED_WAITS == (1, 1)
    kernel = _staged_launch(SKIPPED_WAITS, SKIPPED, interpret=plgpu.InterpretGPUParams(detect_races=True))
    with on_the_host():
        out = np.asarray(kernel())
    columns = np.broadcast_to(np.arange(chunks * width, dtype=np.float32), (rows, chunks * width))
    np.testing.assert_array_equal(out[:rows], columns)
    np.testing.assert_array_equal(out[2 * rows:], columns + 2000.0)


@pytest.mark.parametrize("staging", [stores.staged_chunks, stores.staged], ids=["skipped", "staged"])
def test_a_share_storing_no_rows_issues_no_write_and_no_group(staging):
    """A skipped share writes no buffer and issues no group. Staging it anyway lets a wait
    counted in groups release the buffer while another store still reads it."""
    from ring_protocol import Violation, commits_group, explore, programs

    chunks = len(SKIPPED_WAITS)
    with on_the_host():
        threads, arrivals = programs(_staged_launch(SKIPPED_WAITS, SKIPPED, staging), threads=1)
    [program] = threads
    writes = sum(event.kind == "write" for event in program)
    if staging is stores.staged_chunks:
        groups = sum(map(commits_group, program))
        assert (writes, groups) == (2 * chunks, 2 * chunks), program
        assert explore(threads, arrivals) > 0
        return
    assert writes == 3 * chunks, program
    with pytest.raises(Violation):
        explore(threads, arrivals)


def _padded_loaded(x, *, generation_name: str, slot_rows: int, interpret):
    """Load `x` (`[src_rows, width]`, `src_rows < slot_rows`) into a swizzled `[slot_rows, width]` stage
    via `Family.loaded` (`pads_loaded`) and store the whole stage out so trailing zeros are observed."""
    family = bundles.of(generation_name, jnp.bfloat16).specialized(slot_rows, x.shape[1])
    shape = (slot_rows, x.shape[1])

    def body(x_gmem, out_gmem):
        def scoped(smem, out_smem, barriers):
            def consumer(_wg):
                family.loaded(((x_gmem, smem, barriers.at[0]),))
                family.stored((family.tile_of(smem),), (out_gmem,), smem=out_smem)

            family.scheduled(1, consumer, lambda: None, exclusive=True)

        swizzle = swizzling.copied_swizzle(shape, jnp.bfloat16)
        family.program_scoped(lambda *refs, streams: scoped(*refs),
                              family.staged_memory(shape, jnp.bfloat16, swizzle),
                              family.staged_memory(shape, jnp.bfloat16),
                              family.load_barriers(1), streams={})

    out = jax.ShapeDtypeStruct(shape, jnp.bfloat16)
    return _one_program(family, "padded_loaded", body, out, interpret)(x)


@pytest.mark.parametrize(("generation_name", "slot_rows"), [("sm80", 16), ("sm90", 64)],
                         ids=["sm80", "sm90"])
@COMPILES_ON_CPU
def test_a_family_loads_shorter_rows_zero_filled(generation_name, slot_rows):
    src = np.random.default_rng(11).integers(1, 8, (5, 64)).astype(jnp.bfloat16)
    expected = np.pad(np.asarray(src, np.float32), ((0, slot_rows - src.shape[0]), (0, 0)))
    _interpreted_and_compiled(generation_name, f"padded-loaded-{generation_name}", _padded_loaded,
                              (src,), expected, slot_rows=slot_rows)


def test_a_split_exponential_moves_columns_onto_the_lanes_within_a_16_bit_rounding():
    """`exponentials.exp2_split` gives each emulated column 2^x within an fp16 rounding over fp16's normals
    and a bfloat16 rounding over fp32's (a softmax's weights, read in 16 bits), exactly 0 at -127 and below
    and infinity at 128, as the hardware's flushing exponential does; the counter prices the emulated columns
    as no special-function work; and the split derived for a B200's softmax row, whose exponentials bound it,
    moves whole column groups, none where the lanes are already the busier unit, a B300's twice-as-fast
    exponentials stay below its products, or a TPU states no rate (row 16566: FlashAttention 4's MUFU and FMA
    mix)."""
    from reference_error import assert_within_roundings

    from dew.nn.kernels.templates import cost, exponentials, operation_work

    split = jax.jit(functools.partial(exponentials.exp2_split, emulated=64))
    for dtype, lowest in ((jnp.float16, -14), (jnp.bfloat16, -126)):
        x = np.linspace(lowest, 15, 128 * 128, dtype=np.float32).reshape(128, 128)
        assert_within_roundings(np.asarray(split(x))[:, 64:], np.exp2(x.astype(np.float64))[:, 64:],
                                roundings=1, dtype=dtype)
    edges = np.array([[-np.inf, -1000.0, -127.0, 128.0, 300.0, 0.0, 1.0, -1.0]], np.float32)
    np.testing.assert_array_equal(np.asarray(exponentials.emulated_exp2(edges)),
                                  [[0.0, 0.0, 0.0, np.inf, np.inf, 1.0, 2.0, 0.5]])
    traced = jax.make_jaxpr(functools.partial(exponentials.exp2_split, emulated=64))(
        jax.ShapeDtypeStruct((128, 128), jnp.float32)).jaxpr
    b200 = generation.gpu_target("sm100")
    priced = sum((operation_work.operation_work(eqn.primitive, [v.aval for v in eqn.invars],
                                                [v.aval for v in eqn.outvars], eqn.params, b200,
                                                forms=operation_work.APPROXIMATE_FORMS)
                  for eqn in programs.equations(traced)), cost.Work())
    assert priced.exponentials == 128 * 64
    softmax = cost.Work(operations=2)
    derived = exponentials.emulated_columns(b200, 128, other=softmax, unit=16)
    assert 0 < derived < 128 and derived % 16 == 0
    assert exponentials.emulated_columns(b200, 128, other=cost.Work(operations=64), unit=16) == 0
    # A step whose products take 448 flops a logit: a B200's exponentials still bound it, a B300's, twice as
    # fast, do not.
    products = cost.Work(flops=448, operations=2)
    assert 0 < exponentials.emulated_columns(b200, 128, other=products, unit=16) < 128
    assert exponentials.emulated_columns(generation.gpu_target("sm103"), 128, other=products, unit=16) == 0
    assert exponentials.emulated_columns(generation.gpu_target("v5e"), 128, other=softmax, unit=16) == 0


@pytest.mark.parametrize(("tiles", "axis"), [((6, 4), 0), ((3, 8, 2), 1)], ids=["outer", "inner"])
def test_a_persistent_launch_hands_each_program_its_heaviest_tiles_first(tiles, axis):
    """`persistent.heaviest_first` remaps a persistent launch's tiles so each program, taking every
    `programs`-th tile in turn as `tiled` hands them, meets each tile once and the tiles of a growing axis (a
    causal walk's query blocks) heaviest first, whichever axis grows (row 16566: a longest-processing-time
    order for the last wave's tail)."""
    import itertools

    from dew.nn.kernels.templates import persistent

    order = persistent.heaviest_first(lambda index: index, tiles, axis)
    visited = [order(index) for index in itertools.product(*map(range, tiles))]
    assert sorted(visited) == list(itertools.product(*map(range, tiles)))
    for program in range(5):
        weights = [index[axis] for index in visited[program::5]]
        assert weights == sorted(weights, reverse=True), (program, weights)


def test_a_bodys_exponentials_split_wherever_its_tiles_take_them():
    """`exponentials.split_exponentials` splits each fp32 tile's exponential a body binds directly, inside a
    loop's program too, as `exp2_split` computes it, bit for bit, and leaves a narrower one (a row's
    statistic) to the special-function units (row 16566: the derived softmax binds its exponential
    itself, past any call site a template could swap)."""
    from dew.nn.kernels.templates import exponentials

    def body(tile, column):
        def step(_, carry):
            tile, column = carry
            return jnp.exp2(tile - 1.0), jnp.exp2(column)
        return jax.lax.fori_loop(0, 2, step, (tile, column))

    shapes = (jax.ShapeDtypeStruct((8, 128), jnp.float32), jax.ShapeDtypeStruct((8, 1), jnp.float32))
    closed = jax.make_jaxpr(body)(*shapes)
    split = exponentials.split_exponentials(closed.jaxpr, lambda columns: 32 if columns >= 32 else 0)
    exponentials_bound = [programs.shape_of(eqn.invars[0]) for eqn in programs.equations(split)
                          if eqn.primitive is jax.lax.exp2_p]
    assert sorted(exponentials_bound) == [(8, 1), (8, 96)], exponentials_bound
    tile = np.linspace(-20, 4, 8 * 128, dtype=np.float32).reshape(8, 128)
    column = np.full((8, 1), -3.0, np.float32)
    from jax.extend import core as jcore

    got = jcore.jaxpr_as_fun(type(closed)(split, closed.consts))(tile, column)

    def split_body(tile, column):
        def step(_, carry):
            tile, column = carry
            return exponentials.exp2_split(tile - 1.0, emulated=32), jnp.exp2(column)
        return jax.lax.fori_loop(0, 2, step, (tile, column))

    # The loop compiles whole either way, so its arithmetic is the same instructions.
    for each, wanted in zip(got, split_body(tile, column), strict=True):
        np.testing.assert_array_equal(np.asarray(each), np.asarray(wanted))


def test_a_launch_splits_its_steps_exponentials_at_the_columns_its_step_derives():
    """`exponentials.split_launch` binds a built kernel with its walk's exponentials split at whole column
    groups, as many as its own step's count derives (`derived_split`): a B200 step its exponentials bound
    moves some of a tile's columns onto the lanes, not all, its body traced once, as `mosaic.kernel` builds
    every launch; a walk of its peaks alone, whose step takes no exponential, leaves the exponential it takes
    after its walk whole (row 16566: FlashAttention 4's split, derived from the launch's own body)."""
    from jax.extend import core as jcore

    from dew.nn.kernels.templates import exponentials, mosaic

    traced = []

    def walking(exponentiated: bool):
        def body(x_ref, steps_ref, o_ref):
            traced.append(None)
            x = x_ref[...]

            def step(index, carried):
                shifted = x - mosaic.step_index(index).astype(jnp.float32)
                return carried + jnp.exp2(shifted) if exponentiated else jnp.maximum(carried, shifted)

            # A walk its data decides the trips of, each step marked: what a count reads as one.
            walked = jax.lax.fori_loop(0, steps_ref[0], step, jnp.zeros_like(x))
            o_ref[...] = walked if exponentiated else jnp.exp2(walked)
        return body

    tile = jax.ShapeDtypeStruct((64, 128), jnp.float32)

    def bound(exponentiated: bool) -> list:
        launch = exponentials.split_launch(plgpu.kernel(walking(exponentiated), out_type=tile), 16)
        with generation.assumed("sm100"):
            closed = jax.make_jaxpr(launch)(tile, jax.ShapeDtypeStruct((1,), jnp.int32))
        kernels = [eqn for eqn in programs.equations(closed.jaxpr)
                   if eqn.primitive in programs.NATIVE_KERNELS]
        bodies = [inner for kernel in kernels for inner in jcore.jaxprs_in_params(kernel.params)]
        return [programs.shape_of(eqn.invars[0]) for inner in bodies for eqn in programs.equations(inner)
                if eqn.primitive is jax.lax.exp2_p]

    ((rows, kept),) = bound(exponentiated=True)
    assert (rows, len(traced)) == (64, 1) and 0 < kept < 128 and kept % 16 == 0, (rows, kept, traced)
    assert bound(exponentiated=False) == [(64, 128)]


def test_a_pairs_parts_sum_on_its_leader_through_distributed_shared_memory():
    """`across.summed_across_pair` lowers for a B200's CTA pair: the partner's fp32 part stored into the
    leader's shared memory through the cluster, the leader's barrier waited before it adds (row 16566: a
    2-CTA backward's partial sums reaching one global add)."""
    shape = (64, 128)

    def body(out_gmem):
        def scoped(out_smem, **scratch):
            def store(total):
                _stored(total, out_smem, out_gmem)

            rank = jax.lax.axis_index("cluster").astype(jnp.float32)
            part = plgpu.layout_cast(jnp.full(shape, 1.0, jnp.float32), plgpu.Layout.WGMMA) * (rank + 1.0)
            across.summed_across_pair(part, scratch, store)

        pl.run_scoped(scoped, plgpu.SMEM(shape, jnp.float32), **across.pair_summing(shape))

    summed = _one_pair(body, jax.ShapeDtypeStruct(shape, jnp.float32))

    _lowers_alone(summed, "sm100")
    # The partner's part crosses the cluster as shared-memory bytes the count prices, its role's alone.
    _, partner = _counted(summed, "sm100", warpgroups=1, axis=None, cluster={"cluster": 2}).roles
    assert partner.fixed.shared_bytes == 64 * 128 * 4


@INTERPRETS
def test_an_async_ref_hands_one_roles_values_to_another_turn_by_turn():
    """`handoffs.Buffers` opened (`AsyncRef`) hands a role's values to another round a ring of two buffers,
    each turn's put waiting for the turn two before to be given back, so five turns sum as stored, and the
    producer's drain leaves its barriers clean for a later scope (row 16566: Tawa's asynchronous reference
    between compute roles)."""
    turns, block = 5, (8, 128)
    buffers = handoffs.Buffers(2, block, jnp.float32)

    def body(out_gmem):
        def scoped(slots, full, empty, out_smem):
            ref = buffers.opened(slots, full, empty)
            wg = jax.lax.axis_index("wg")

            @pl.when(wg == 0)
            def _():
                @pl.loop(0, turns)
                def _(counter):
                    ref.put(ref.turn(counter), jnp.full(block, 1.0, jnp.float32) * (counter + 1).astype(
                        jnp.float32))

                ref.drain(turns)

            @pl.when(wg == 1)
            def _():
                def step(counter, total):
                    turn = ref.turn(counter)
                    value = ref.get(turn)[...]
                    ref.release(turn)
                    return total + value

                _stored(jax.lax.fori_loop(0, turns, step, jnp.zeros(block, jnp.float32)), out_smem, out_gmem)

        pl.run_scoped(scoped, *buffers.scratch(), plgpu.SMEM(block, jnp.float32), collective_axes="wg")

        # A later scope's barrier over the same shared memory, which starts clean only past the drain.
        def met(barrier):
            plgpu.barrier_arrive(barrier)
            plgpu.barrier_wait(barrier)

        pl.run_scoped(met, plgpu.Barrier(num_arrivals=2), collective_axes="wg")

    summed = _warp_groups(body, block, INTERPRETED)()
    np.testing.assert_array_equal(np.asarray(summed), np.full(block, turns * (turns + 1) / 2, np.float32))


def _stored(value, smem, gmem) -> None:
    """`value` written to `smem`, fenced and copied to device memory at `gmem`, its copy awaited."""
    smem[...] = value
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(smem, gmem)
    plgpu.wait_smem_to_gmem(0)


def _one_pair(body, out_type):
    """A kernel of `body` on one cluster of two CTAs (a pair, along `rings.CLUSTER`; the grid counts
    clusters), its output `out_type`."""
    return plgpu.kernel(body, out_type=out_type, grid=(1,), grid_names=("x",), cluster=(2,),
                        cluster_names=(rings.CLUSTER,), compiler_params=mosaic.compiler_params())


def _lowers_alone(kernel, target: str) -> None:
    """`kernel` (taking no operands) lowers for `target` to one Mosaic GPU call."""
    from dew.nn.kernels.lowered import kernel_calls

    lowered = lowered_for(kernel, (), target)
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"]


def _counted(kernel, target: str, **settings):
    """`kernel`'s body as the counter counts a launch's (`emission.emitted`) on `target`, in a kernel's
    forms (so its controls are priced as its architecture lowers them): each role's work."""
    from jax.extend import core as jcore

    from dew.nn.kernels.templates import emission, operation_work

    closed = jax.make_jaxpr(kernel)()
    (body,) = [inner for eqn in programs.equations(closed.jaxpr) if eqn.primitive in programs.NATIVE_KERNELS
               for inner in jcore.jaxprs_in_params(eqn.params)]
    with generation.assumed(target):
        return emission.emitted(body, **settings, forms=operation_work.APPROXIMATE_FORMS)


def test_a_launch_claiming_pending_tiles_lowers_and_is_counted():
    """A launch whose programs claim pending tiles as they free (`plgpu.dynamic_scheduling_loop`, a B200's
    cluster launch control) lowers and is counted, each claim's read of its 16-byte answer and its one write
    a CTA (`transfer_work.ACROSS_CLUSTER`) priced with the walk (row 16566: a persistent launch's tiles
    balanced as it runs, with no second protocol beside JAX's)."""
    row = (128,)

    def body(out_gmem):
        def scoped(out_smem):
            @plgpu.dynamic_scheduling_loop(("x",), thread_axis="wg")
            def _(loop):
                index = loop.index[0]

                @pl.when(jax.lax.axis_index("wg") == 0)
                def _():
                    _stored(jnp.full(row, 1, jnp.int32) * index, out_smem, out_gmem.at[index])

        pl.run_scoped(scoped, plgpu.SMEM(row, jnp.int32), collective_axes="wg")

    claimed = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((8, *row), jnp.int32), grid=(8,),
                           grid_names=("x",), num_threads=2, thread_name="wg",
                           compiler_params=mosaic.compiler_params())
    _lowers_alone(claimed, "sm100")
    # The warpgroup that stages no output: its ask (its CTA's answer written once, for the first warpgroup)
    # and its query's read of the answer.
    _, asking = _counted(claimed, "sm100", warpgroups=2, axis="wg").roles
    assert asking.fixed.shared_bytes == 16


def test_a_scheduler_hands_the_tiles_it_claims_to_its_roles():
    """`persistent.claiming` claims a launch's tiles as its program frees them (a B200's cluster launch
    control) and hands each to the launch's other roles through an `AsyncRef` (`claimed`), each visiting
    each tile once: it lowers for a B200 and is counted, the scheduler's claims priced (row 16566 D: MPK's
    scheduler and its workers)."""
    from dew.nn.kernels.templates import persistent

    row = (128,)
    buffers = persistent.claims(1)

    def body(out_gmem):
        def scoped(out_smem, slots, full, empty, **allocations):
            tiles = buffers.opened(slots, full, empty)
            wg = jax.lax.axis_index("wg")

            @pl.when(wg == 1)
            def _():
                persistent.claiming(("x",), tiles, allocations)

            @pl.when(wg == 0)
            def _():
                def visit(counter, scheduled, done):
                    del counter, done
                    tile = scheduled.tile
                    _stored(jnp.full(row, 1, jnp.int32) * tile, out_smem, out_gmem.at[tile])

                def schedule(index):
                    return persistent.Scheduled(active=True, steps=1, views={}, tile=index[0])

                persistent.claimed(tiles, schedule, visit)

        pl.run_scoped(scoped, plgpu.SMEM(row, jnp.int32), *buffers.scratch(),
                      **persistent.claiming_scratch(("x",)), collective_axes="wg")

    scheduled = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((8, *row), jnp.int32), grid=(8,),
                             grid_names=("x",), num_threads=2, thread_name="wg",
                             compiler_params=mosaic.compiler_params())
    _lowers_alone(scheduled, "sm100")
    # The scheduler's ask and read of each claim's answer, beside its hand-offs' stores.
    _, scheduler = _counted(scheduled, "sm100", warpgroups=2, axis="wg").roles
    assert scheduler.fixed.shared_bytes >= 2 * 16


def test_a_pairs_parts_total_on_both_of_its_ctas():
    """`across.total_across_pair` lowers for a B200's CTA pair and is counted: the partner's part crosses to
    the leader and the leader's total back, each the tile's bytes in the role that stores it (row 16566 C1:
    a row wider than one CTA's shared memory reduced over a pair, each half then mapped by its total)."""
    shape = (64, 128)

    def body(out_gmem):
        def scoped(out_smem, **scratch):
            rank = jax.lax.axis_index("cluster").astype(jnp.float32)
            part = plgpu.layout_cast(jnp.full(shape, 1.0, jnp.float32), plgpu.Layout.WGMMA) * (rank + 1.0)
            cta = jax.lax.axis_index("cluster")
            _stored(across.total_across_pair(part, scratch), out_smem, out_gmem.at[cta])

        pl.run_scoped(scoped, plgpu.SMEM(shape, jnp.float32), **across.pair_totaling(shape))

    totaled = _one_pair(body, jax.ShapeDtypeStruct((2, *shape), jnp.float32))
    _lowers_alone(totaled, "sm100")
    leader, partner = _counted(totaled, "sm100", warpgroups=1, axis=None, cluster={"cluster": 2}).roles
    tile = 64 * 128 * 4
    assert (leader.fixed.shared_bytes >= tile, partner.fixed.shared_bytes >= tile) == (True, True)


def _peer_exchange(fault: str | None = None):
    """A CTA pair's kernel exchanging halves through `handoffs.PeerBuffers` over two turns of one slot: each
    CTA's warpgroup gives its part of its own CTA's slot and the same part of its peer's (`given`) and states
    its slot filled (`filled`), and the leader's collective products read both CTAs' slots (`get`), their
    commit giving them back on both (`release`). A `fault`: each CTA giving its slot back itself ("local"),
    or the leader's products reading on its own slot's fill alone ("unfilled")."""
    from dew.nn.kernels.templates import handoffs, rings

    buffers = handoffs.PeerBuffers(1, (2, 64, 64), jnp.bfloat16)
    left = plgpu.SMEM((128, 64), jnp.bfloat16, transforms=swizzling.swizzle_transforms(jnp.bfloat16, 128))

    def body(out_gmem):
        def scoped(slots, full, empty, ready, lhs, acc):
            peers = buffers.opened(slots, full, empty, ready)
            cta = jax.lax.axis_index(rings.CLUSTER)
            lhs[...] = jnp.zeros(lhs.shape, lhs.dtype)
            plgpu.commit_smem()
            for counter in range(2):
                turn = peers.turn(counter)
                peers.given(turn, jnp.full((64, 64), counter + 1, jnp.bfloat16),
                            jnp.full((64, 64), counter + 3, jnp.bfloat16), at=(cta,), peer_index=1 - cta)
                if fault != "unfilled":
                    peers.filled(turn)

                @pl.when(cta == 0)
                def _(turn=turn, counter=counter):
                    if fault == "unfilled":
                        plgpu.barrier_wait(full.at[turn.slot], phase=turn.rotation)
                    slot = slots.at[turn.slot] if fault == "unfilled" else peers.get(turn)
                    for part in range(2):
                        plgpu.tcgen05_mma(acc, lhs, slot.at[part], accumulate=bool(counter or part),
                                          collective_axis=rings.CLUSTER)
                    if fault != "local":
                        peers.release(turn)

                if fault == "local":
                    handoffs.AsyncRef.release(peers, turn)
            peers.drain(2)

            @pl.when(cta == 0)
            def _():
                plgpu.copy_smem_to_gmem(slots.at[0], out_gmem)
                plgpu.wait_smem_to_gmem(0)

        pl.run_scoped(scoped, *buffers.scratch(), left, plgpu.TMEM((128, 128), jnp.float32, collective=True))

    return _one_pair(body, jax.ShapeDtypeStruct((2, 64, 64), jnp.bfloat16))


def test_a_pairs_peer_buffers_are_read_whole_and_rewritten_once_the_leaders_products_read_them():
    """`handoffs.PeerBuffers` over two turns of one slot: each CTA of a pair writes its part of its own slot
    and stores the same part into its peer's (`async_store_smem`, its bytes on the peer's barrier), states
    its slot filled on the leader's barrier, and the leader's collective products read both CTAs' slots,
    their commit giving them back on both, so neither CTA rewrites a slot a product reads, whichever runs
    ahead, in every interleaving (a 2-CTA backward's dS, each CTA's query half of both CTAs' slots); each
    CTA giving its slot back itself, or the leader reading on its own slot's fill alone, races the
    products' reads. It lowers for a B200, as does a pair's 64-row accumulator in its own layout
    (`Tcgen05Issuer.tensor_memory`'s `layout`: a 2-CTA backward's dQᵀ)."""
    from ring_protocol import Violation, explore, programs

    with on_the_host():
        threads, arrivals = programs(_peer_exchange(), threads=1, cluster=2)
        assert explore(threads, arrivals) > 0
        for fault in ("local", "unfilled"):
            threads, arrivals = programs(_peer_exchange(fault), threads=1, cluster=2)
            with pytest.raises(Violation):
                explore(threads, arrivals)
    _lowers_alone(_peer_exchange(), "sm100")
    _lowers_alone(_m64_collective_round_trip(), "sm100")


def _m64_collective_round_trip():
    """A pair's kernel storing a 64-row tile into tensor memory in the 64-row collective layout
    (`mosaic_sm100.PAIR.tensor_memory`'s `layout`) and reading it back out to its output."""
    from dew.nn.kernels.templates import mosaic_sm100, rings

    shape = (64, 64)

    def body(out_gmem):
        def scoped(tmem, stage):
            plgpu.async_store_tmem(tmem, plgpu.layout_cast(jnp.zeros(shape, jnp.float32),
                                                           plgpu.Layout.TCGEN05_M64_COLLECTIVE(64)))
            plgpu.commit_tmem()
            stage[...] = plgpu.async_load_tmem(tmem, layout=plgpu.Layout.TCGEN05_M64_COLLECTIVE(64))
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(stage, out_gmem.at[jax.lax.axis_index(rings.CLUSTER)])
            plgpu.wait_smem_to_gmem(0)

        pl.run_scoped(scoped, mosaic_sm100.PAIR.tensor_memory(
            shape, layout=plgpu.TMEMLayout.M64_COLLECTIVE_LAYOUT(64)), plgpu.SMEM(shape, jnp.float32))

    return _one_pair(body, jax.ShapeDtypeStruct((2, *shape), jnp.float32))


def test_a_signal_over_a_pair_completes_once_both_ctas_arrive():
    """`mosaic_sm100.Signals` over a CTA pair (`topology`) is the cluster's barrier, which each CTA's role
    arrives at and the leader waits on: it lowers for a B200 (row 16566: a 2-CTA backward's hand-offs, its
    leader issuing once both CTAs' compute warpgroups have written their halves)."""
    from dew.nn.kernels.templates import mosaic_sm100

    signals = mosaic_sm100.Signals(1, tensor_core=False, topology=mosaic_sm100.PAIRED)
    row = (128,)

    def body(out_gmem):
        def scoped(barriers, out_smem):
            signal = signals.opened(barriers)
            turn = signal.turn(0)
            plgpu.barrier_arrive(barriers.at[turn.slot])

            @pl.when(jax.lax.axis_index("cluster") == 0)
            def _():
                signal.wait(turn)
                _stored(jnp.ones(row, jnp.float32), out_smem, out_gmem)

        pl.run_scoped(scoped, signals.scratch(), plgpu.SMEM(row, jnp.float32))

    signaled = _one_pair(body, jax.ShapeDtypeStruct(row, jnp.float32))
    _lowers_alone(signaled, "sm100")


def test_a_claiming_launchs_planned_shared_memory_is_what_its_persist_scopes():
    """A tcgen05 persistent launch claiming its tiles plans the shared memory its `persist` scopes: its
    claims' buffers and barriers and the cluster launch control's answers and barriers beside its accumulator
    turns' barriers (`persist_scratch`'s `claimed`), more than a fixed walk's (row 16566 D)."""
    from dew.nn.kernels.templates import mosaic_sm100

    family = mosaic_sm100.RINGS
    with generation.assumed("sm100"):
        fixed, _ = family.persist_scratch(1)
        claimed, _ = family.persist_scratch(1, claimed=("tiles",))
        planned = (resources.shared_bytes(family, resources.Scope(program=fixed)),
                   resources.shared_bytes(family, resources.Scope(program=claimed)))
    # Two claims of a grid index (int32), and two 16-byte answers, each array aligned, and eight barriers.
    alignment, barrier = resources.SMEM_ALIGNMENT, resources.BARRIER_BYTES
    assert planned[1] - planned[0] == 2 * alignment + 8 * barrier


def test_a_bodys_residues_walk_a_callee_shared_at_every_level_once_a_level():
    """`provenance.congruences` of a body whose every level calls one jitted body twice states its result's
    residue (even, as its innermost body's product by two is), walking the shared callee once a level: 30
    levels, which walked once a path are a billion walks (a launch count's analysis under a hook's nested
    calls)."""
    from dew.nn.kernels.templates import provenance

    def level(inner):
        return jax.jit(lambda x: inner(x) + inner(x))

    nested = jax.jit(lambda x: x * 2)
    for _ in range(30):
        nested = level(nested)
    closed = jax.make_jaxpr(nested)(jnp.int32(0))
    assert provenance.congruences(closed.jaxpr)[closed.jaxpr.outvars[0]] == (0, 2)


def test_a_tcgen05_family_turned_to_a_count_is_one_family_and_lays_row_tiled_scale_slots_along_columns():
    """`Tcgen05Rings.turned`: one accumulator turn or two, each count one family however often asked (a cache
    keyed by a family hits), turned back to its own count the family itself, any other count none; a
    block-scale slot of two tiles of rows (a 256-column pair product's matrix scales, an MXFP8 step's four
    scales a row) takes its two tiles' columns, twice a one-tile slot's, within tensor memory
    (`stream_tensor_columns`, the slot a slice of whole tiles of rows); one two tiles of scale columns wide
    too (an NVFP4 step's eight scales a row), which the pinned JAX's tensor-memory refs slice by rows no
    more, more than all of tensor memory, so no tile is derived holding one."""
    from dew.nn.kernels.templates import mosaic_sm100

    pair = mosaic_sm100.PAIR
    one = pair.turned(1)
    assert (one.turns, one is pair.turned(1), one.turned(2) is pair, pair.turned(2) is pair,
            pair.turned(3)) == (1, True, True, True, None)
    with generation.assumed("sm100"):
        columns = generation.gpu_target().tmem_columns
        scales = jnp.float8_e8m0fnu
        single = one.stream_tensor_columns({"rows": ((1, 1, 32, 16), scales)}, 5)
        double = one.stream_tensor_columns({"matrix": ((2, 1, 32, 16), scales)}, 5)
        assert (double, double <= columns) == (2 * single, True), (single, double, columns)
        assert one.stream_tensor_columns({"matrix": ((2, 2, 32, 16), scales)}, 5) > columns


def test_a_persistent_tiles_finish_is_counted_once_whether_it_walks_the_tile_or_not():
    """A persistent consumer's finish of a tile, one it walks or one it walks none of (`persistent.tiled`:
    an inactive tile finished from a walk of no steps), is one arm of one conditional: an H100 count takes
    the costlier arm, its store of one 128-element fp32 row, once a tile (row 16687: two `when`s, each
    storing, counted both)."""
    from dew.nn import programs
    from dew.nn.kernels.templates import cost, emission, mosaic_sm90, persistent

    family, tiles = mosaic_sm90.WGMMA, 4

    def body(out_gmem, smem):
        def schedule(index):
            # Every other tile active; a kernel closes over no array constant.
            return index[0] % 2 == 0, jnp.int32(1), {}, index[0]

        def issue(wg, tile, walk, *, active):
            del wg, walk, active
            return (jnp.full((128,), tile, jnp.float32),)

        def finish(wg, tile, accumulators, store, *, active):
            del wg, store, active
            plgpu.wait_smem_to_gmem(0)
            smem[...] = accumulators[0]
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(smem, out_gmem.at[tile])

        persistent.consumed(family, (tiles,), schedule, issue, finish, None, 0,
                            lambda counter, scheduled, done: persistent.unwalked(family), axis="sm")
        plgpu.wait_smem_to_gmem(0)

    interpreted = False
    kernel = _warp_groups(body, (tiles, 128), interpreted, plgpu.SMEM((128,), jnp.float32), groups=1)
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(kernel)()
        (launch,) = (equation for equation in programs.equations(traced.jaxpr)
                     if equation.primitive in programs.NATIVE_KERNELS)
        (role,) = emission.emitted_of(launch, cost.Stated(steps=1, tiles=tiles)).roles
    assert role.tiled.device_bytes == 128 * 4, role.tiled


@INTERPRETS
@pytest.mark.parametrize("stated", [{}, {1: 0}], ids=["none-stated", "an-array-stated"])
def test_a_launch_stating_its_own_aliases_takes_a_ref_in_place_beside_them(stated):
    """A Mosaic GPU launch stating its own `input_output_aliases` (none, or its array operand aliased to its
    output) called with a ref it adds into, interpreted: it runs, the ref holding what it added and its
    output what it wrote, the stated aliases taken beside the ref's (`launches.InPlace`); passed again
    beside the ref's, they raised a duplicate keyword (`TypeError`, row 16920)."""
    def added(acc_ref, x_ref, out_ref):
        plgpu.store(acc_ref, acc_ref[...] + x_ref[...], optimized=False)
        plgpu.store(out_ref, x_ref[...] + 1.0, optimized=False)

    shape = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    launch = launches.kernel(added, name="added_beside", out_type=shape, input_output_aliases=stated,
                             interpret=plgpu.InterpretGPUParams())

    @jax.jit
    def run(x, start):
        held = jax.new_ref(start)
        out = launch(held, x)
        return jax.freeze(held), out

    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    start = np.full((128, 64), 2.0, np.float32)
    held, out = run(x, start)
    np.testing.assert_array_equal(held, start + x)
    np.testing.assert_array_equal(out, x + 1.0)


@INTERPRETS
def test_a_ref_its_launch_states_an_alias_of_is_written_through_that_output():
    """A Mosaic GPU launch whose caller states its ref operand aliased to its output, interpreted: its body
    handed that output's ref in the ref's place, holding the ref's value as it begins, and the ref written
    back from that output, which the call returns too (`launches.InPlace`; refused before, row 16921's
    review)."""
    def added(acc_ref, x_ref, out_ref):
        plgpu.store(out_ref, acc_ref[...] + x_ref[...], optimized=False)

    shape = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    launch = launches.kernel(added, name="added_through", out_type=shape, input_output_aliases={0: 0},
                             interpret=plgpu.InterpretGPUParams())

    @jax.jit
    def run(x, start):
        held = jax.new_ref(start)
        out = launch(held, x)
        return jax.freeze(held), out

    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    start = np.full((128, 64), 2.0, np.float32)
    held, out = run(x, start)
    np.testing.assert_array_equal(held, start + x)
    np.testing.assert_array_equal(out, start + x)


@INTERPRETS
def test_a_launch_of_no_ref_keeps_the_aliases_its_caller_states():
    """A Mosaic GPU launch of array operands alone whose caller states its operand aliased to its output,
    interpreted: its output begins as the operand it is aliased to, so a body adding into it adds to that
    operand (`launches.kernel`'s plain launch; the ref adapter's parameters, popped of the aliases, dropped
    them from it, row 16920's review)."""
    def incremented(x_ref, out_ref):
        del x_ref
        plgpu.store(out_ref, out_ref[...] + 1.0, optimized=False)

    shape = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    launch = launches.kernel(incremented, name="incremented", out_type=shape, input_output_aliases={0: 0},
                             interpret=plgpu.InterpretGPUParams())
    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    np.testing.assert_array_equal(jax.jit(launch)(x), x + 1.0)


@INTERPRETS
def test_a_launch_adding_into_a_ref_that_varies_over_a_manual_axis_runs_under_check_vma():
    """A Mosaic GPU launch adding a pair of operands (one operand, a tuple: a pytree of arrays) into a buffer
    it is handed in place (a ref, `jax.new_ref`: an accumulator's zeros, a replay's rows) within a check_vma
    shard_map, the ref varying over the map's manual axis, and a launch summing such a pair into an output
    of its own, interpreted: each runs, the buffer holding what its program added (`launches.kernel` takes
    the ref as its value aliased to an output of its own; Mosaic GPU's launch refuses a varying ref, so an
    A100 GEMM replaying its tiles into the rows it stored could not trace under such a map, row 16841)."""
    def added(pair, acc_ref):
        plgpu.store(acc_ref, acc_ref[...] + pair[0][...] + pair[1][...], optimized=False)

    def summed(pair, out_ref):
        plgpu.store(out_ref, pair[0][...] + pair[1][...], optimized=False)

    interpret = plgpu.InterpretGPUParams()
    add = launches.kernel(added, name="added_into", out_type=(), interpret=interpret)
    pair_type = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    total = launches.kernel(summed, name="summed_pair", out_type=pair_type, interpret=interpret)
    mesh = jax.make_mesh((1,), ("x",), axis_types=(jax.sharding.AxisType.Explicit,))
    rows = jax.sharding.PartitionSpec("x")

    @jax.jit
    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(rows, rows), out_specs=(rows, rows),
                       check_vma=True)
    def accumulated(x, start):
        held = jax.new_ref(start)
        add((x, x), held)
        return jax.freeze(held), total((x, start))

    placed = jax.sharding.NamedSharding(mesh, rows)
    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    start = np.full((128, 64), 2.0, np.float32)
    held, summed_pair = accumulated(jax.device_put(x, placed), jax.device_put(start, placed))
    np.testing.assert_array_equal(held, start + 2 * x)
    np.testing.assert_array_equal(summed_pair, x + start)
