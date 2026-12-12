"""`dew.nn.kernels.templates.mosaic`'s rings, walks, issuers and stores under Mosaic GPU's interpreter, which
is coverage, not proof (its waits are no-ops); each kernel also lowers here and runs in the GPU gate."""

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
from dew.nn.kernels import generation, launches, targets
from dew.nn.kernels.templates import (
    across,
    block_reads,
    bundles,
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


def _first_step(tile):
    """A tile's first step when tile `t` takes `t + 1` steps: the steps the tiles before it took."""
    return tile * (tile + 1) // 2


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

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((TILES, *BLOCK), jnp.float32), grid=(1,),
                        grid_names=("sm",), num_threads=consumers + 1, thread_name="wg",
                        compiler_params=mosaic.compiler_params(), interpret=interpret)(x)


def _expected(x):
    blocks = np.asarray(x, np.float32).reshape(-1, *BLOCK)
    return np.stack([blocks[_first_step(tile):_first_step(tile) + tile + 1].sum(0) for tile in range(TILES)])


def _stream():
    """Small integers, so any tile's sum is exact in fp32 whatever its order: NumPy's, as a site's draws are
    (a GPU tier's prepare computes on no device)."""
    steps = _first_step(TILES)
    return np.random.default_rng(0).integers(-64, 64, (steps * BLOCK[0], BLOCK[1])).astype(jnp.bfloat16)


@INTERPRETS
@pytest.mark.parametrize("consumers", [1, 2])
def test_a_ring_streams_tiles_of_their_own_trip_counts(consumers):
    """A ring's counter across persistent tiles of one, two and three steps over two slots, one consumer
    or two sharing each slot: each tile sums exactly its own steps' blocks."""
    x = _stream()
    summed = _ring_sums(x, interpret=INTERPRETED, consumers=consumers)
    np.testing.assert_array_equal(np.asarray(summed), _expected(x))


@pytest.mark.parametrize("consumers", [1, 2])
def test_the_ring_lowers_for_an_h100(consumers):
    """The ring lowers for an H100 on any host; so does a clustered grid's coordinate read afresh at each
    use (`block_reads.fresh_index`), divided by its cluster's extent."""
    def fresh(o_ref):
        with launches.tracing_body(interpret=False):
            read = functools.partial(block_reads.fresh_index, grid_names=("a", "b", "c"), cluster=(2,))
            total = sum(read("a") for _ in range(consumers + 1)) + read("b") + read("c")
            o_ref[...] = jax.lax.broadcast(total, (128,))

    x = jax.ShapeDtypeStruct(_stream().shape, jnp.bfloat16)
    read = plgpu.kernel(fresh, out_type=jax.ShapeDtypeStruct((128,), jnp.int32), grid=(2, 3, 4),
                        grid_names=("a", "b", "c"), cluster=(2,), cluster_names=("pair",))
    kept: list = []
    lowered_for(functools.partial(_ring_sums, interpret=False, consumers=consumers), (x,), "sm90")
    lowered_for(read, (), "sm90", kept=kept)
    reads = [equation.params["mgpu_fn"] for equation in programs.equations(kept[0].jaxpr.jaxpr)
             if equation.primitive.name == "inline_mgpu"]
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
    """The ring's kernel compiled and run on an H100, where the interpreter's no-op waits are real, its
    program compiled in a tier's prepare (`ahead_arm`)."""
    x = _stream()
    summed = ahead_arm(jax.jit(functools.partial(_ring_sums, interpret=False, consumers=consumers)),
                       f"a ring's tile sums: {consumers} consumers")(x)
    np.testing.assert_array_equal(np.asarray(summed), _expected(x))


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
    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((tiles + 1, 128), jnp.float32), grid=(1,),
                        grid_names=("sm",), num_threads=2, thread_name="wg",
                        scratch_types=[family.turn_barriers(2, named=named), meeting,
                                       plgpu.SMEM((2, 128), jnp.float32)],
                        compiler_params=mosaic.compiler_params(), interpret=interpret)()


def _turned_expected(steps: tuple[int, ...]) -> np.ndarray:
    """`_turned_tiles`' rows: the k-th active tile's taker consumer k % 2, inactive rows never written (the
    interpreter's and an untouched output's zeros alike are not read: only active rows and the last)."""
    rows, taker = np.zeros((len(steps) + 1, 128), np.float32), 0
    for tile, taken in enumerate(steps):
        if taken:
            rows[tile] = tile + 1 + 1000 * taker
            taker = 1 - taker
    rows[-1] = 7.0
    return rows


def _turned_rows(steps: tuple[int, ...], got) -> np.ndarray:
    """`got`'s rows `_turned_expected` states: its active tiles' and its last."""
    kept = [tile for tile, taken in enumerate(steps) if taken] + [len(steps)]
    return np.asarray(got)[kept]


@INTERPRETS
@pytest.mark.parametrize("case", sorted(TURNED))
def test_two_consumers_take_their_tiles_in_turn_whatever_tiles_are_active(case):
    """Ping-pong's turns alternate over the active tiles alone, every barrier's phases whole at the end (no
    hang), and a second barrier of the consumers' own is met past them."""
    steps = TURNED[case]
    got = _turned_tiles(steps, interpret=INTERPRETED)
    np.testing.assert_array_equal(_turned_rows(steps, got), _turned_rows(steps, _turned_expected(steps)))


def two_consumers_take_their_tiles_in_turn_on_an_h100(case):
    """`_turned_tiles` compiled and run on an H100, its turns and its meeting named hardware barriers the
    launch's lowering numbers apart, its program compiled in a tier's prepare (`ahead_arm`)."""
    steps = TURNED[case]
    got = ahead_arm(jax.jit(functools.partial(_turned_tiles, steps, interpret=False)),
                    f"two consumers' turns: {case}")()
    np.testing.assert_array_equal(_turned_rows(steps, got), _turned_rows(steps, _turned_expected(steps)))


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

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((2, 128), jnp.float32), grid=(1,),
                        grid_names=("sm",), num_threads=2, thread_name="wg",
                        scratch_types=[*mosaic_sm90.WGMMA.exchange(2), plgpu.SMEM((2, 128), jnp.float32),
                                       plgpu.SMEM((2, 128), jnp.float32)],
                        compiler_params=mosaic.compiler_params(), interpret=interpret)()


def _exchanged_expected() -> np.ndarray:
    """`_exchanged_steps`' rows: each consumer's sum of both shares over every step."""
    return np.full((2, 128), sum(20 * index + 3 for index in range(EXCHANGED_STEPS)), np.float32)


@INTERPRETS
def test_two_consumers_exchange_a_block_a_step_at_a_time():
    """Two consumers' exchange of a block (`mosaic.Exchange`) a step at a time: each step's whole block read
    by both is both shares of that step, never a share of the last step's nor the next's."""
    np.testing.assert_array_equal(np.asarray(_exchanged_steps(interpret=INTERPRETED)), _exchanged_expected())


def two_consumers_exchange_a_block_on_an_h100():
    """`_exchanged_steps` compiled and run on an H100, its barriers named hardware ones the launch's lowering
    numbers, its program compiled in a tier's prepare (`ahead_arm`)."""
    got = ahead_arm(jax.jit(functools.partial(_exchanged_steps, interpret=False)),
                    "two consumers' named exchange")()
    np.testing.assert_array_equal(np.asarray(got), _exchanged_expected())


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


def _issued_sums(a, b, c, d, exponent, *, retired: bool):
    """`restored(a @ b, exponent) + c @ d` by one issuer (`operands.Issuer.summed`) on warpgroup MMA: `a`
    scaled (`product.Scaled`) in an accumulator of its own, `c` plain, each staged into its product's
    buffer; `retired`, each product done before the next is formed."""
    from dew.nn.kernels.templates import mosaic_sm90, operands, product

    family = mosaic_sm90.FED  # one warpgroup, no producer
    tile = ((ISSUED, ISSUED), jnp.bfloat16)
    call = _Call(family)

    def body(a_gmem, b_gmem, c_gmem, d_gmem, exponent_gmem, out_gmem):
        def scoped(staged, b_smem, d_smem):
            b_smem[...], d_smem[...] = b_gmem[...], d_gmem[...]
            issuer = operands.Issuer(call, {"scaled": (staged,), "plain": (staged,)},
                                     restored=lambda value, k: value * jnp.exp2(k.astype(jnp.float32)))
            products = iter([("scaled", product.Scaled(a_gmem[...], exponent_gmem[0]),
                              operands.Parts((b_smem,), jnp.bfloat16)),
                             ("plain", c_gmem[...], operands.Parts((d_smem,), jnp.bfloat16))])
            out_gmem[...] = issuer.summed(products, retired=retired)

        swizzling.run_scoped(scoped, *(plgpu.SMEM(*tile) for _ in range(3)), collective_axes="wg")

    out = jax.ShapeDtypeStruct((ISSUED, ISSUED), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=True, name="issued")(a, b, c, d, exponent)


@INTERPRETS
@pytest.mark.parametrize("retired", [False, True])
def test_a_scaled_operands_product_is_summed_apart_and_restored(retired):
    """A scaled operand's product restored and a plain one's summed by one issuer through one staging
    buffer: exactly `2**k a @ b + c @ d`, products retired one at a time or not."""
    keys = jax.random.split(jax.random.key(2), 4)
    a, b, c, d = (jax.random.randint(key, (ISSUED, ISSUED), -4, 4).astype(jnp.bfloat16) for key in keys)
    exponent = jnp.array([3], jnp.int32)
    summed = _issued_sums(a, b, c, d, exponent, retired=retired)
    f32 = [np.asarray(x, np.float32) for x in (a, b, c, d)]
    np.testing.assert_array_equal(np.asarray(summed), 8 * f32[0] @ f32[1] + f32[2] @ f32[3])


def _carried_sums(a, b, c, d):
    """`a @ b + c @ d` issued in place into an accumulator a walk carries (`Issuer.summed`'s `into`): `a`
    a register left operand (wgmma's register form), `c` staged into a shared buffer."""
    from dew.nn.kernels.templates import mosaic_sm90, operands

    family = mosaic_sm90.FED  # one warpgroup, no producer
    call = _Call(family)

    def body(a_gmem, b_gmem, c_gmem, d_gmem, out_gmem):
        def scoped(staged, b_smem, d_smem):
            b_smem[...], d_smem[...] = b_gmem[...], d_gmem[...]
            issuer = operands.Issuer(call, {"registered": 1, "plain": (staged,)})
            products = (("registered", a_gmem[...], operands.Parts((b_smem,), jnp.bfloat16)),
                        ("plain", c_gmem[...], operands.Parts((d_smem,), jnp.bfloat16)))
            out_gmem[...] = issuer.summed(products, retired=True, into=family.zeros((ISSUED, ISSUED)))

        swizzling.run_scoped(scoped, *(plgpu.SMEM((ISSUED, ISSUED), jnp.bfloat16) for _ in range(3)),
                             collective_axes="wg")

    out = jax.ShapeDtypeStruct((ISSUED, ISSUED), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=True, name="carried")(a, b, c, d)


@INTERPRETS
def test_products_issue_in_place_into_a_carried_accumulator():
    """Interpreted: a register-operand product and a staged one, issued into one carried accumulator in
    place: exactly `a @ b + c @ d`."""
    keys = jax.random.split(jax.random.key(3), 4)
    a, b, c, d = (jax.random.randint(key, (ISSUED, ISSUED), -4, 4).astype(jnp.bfloat16) for key in keys)
    f32 = [np.asarray(x, np.float32) for x in (a, b, c, d)]
    np.testing.assert_array_equal(np.asarray(_carried_sums(a, b, c, d)), f32[0] @ f32[1] + f32[2] @ f32[3])


def _merged(partials, combine, *, exchanged: bool = False):
    """`partials`' leading slices, a program's partial each of one tile, merged by `combine`
    (`Family.fixed_up`) in the tile's first program, walked last; `exchanged`, through shared buffers by
    TMA (`stores.PartialBuffers`)."""
    from dew.nn.kernels.templates import mosaic_sm90, stores, swizzling

    family = mosaic_sm90.FED  # one warpgroup, no producer
    slices, block = partials.shape[0], partials.shape[1:]

    def body(partials_gmem, out_gmem, slots_gmem):
        # The interpreter walks the grid in order, so the tile's first program is its last.
        program = slices - 1 - jax.lax.axis_index("programs")

        def store(merged):
            out_gmem[...] = merged

        def fixed_up(exchange=None):
            family.fixed_up(plgpu.load(partials_gmem.at[program], optimized=False), slots_gmem, None, program,
                            0, slices, store, combine=combine, exchange=exchange)

        if not exchanged:
            fixed_up()
            return
        union = stores.exchanged_staging(plgpu.SMEM((1, 2, block[0], 64), jnp.bfloat16), 1, block[0])
        def scoped(chunks, held):
            fixed_up(stores.PartialBuffers(chunks[1].at[0], held, 0))

        swizzling.run_scoped(scoped, union, stores.exchange_barriers(1), collective_axes="wg")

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
                        staging: tuple[int, int] | None = None, consumers: int = 1,
                        segments: Callable = lambda step, wg: step):
    """`x @ w` a tile at a time through `family`'s persistent walk (`Family.persist`), each tile the
    family's least rows covering `rows`, storing `rows`, the middle tile multiplying nothing; launched for
    `resident` programs a multiprocessor, its output staged per `staging`. Two `consumers` each walk every
    tile and the first stores it, as a balanced tail's last arrival does; consumer `wg` walks
    `segments(step, wg)`."""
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
                del tile, active

                return walk(segments(_multiplying(family, 'x', 'w', interpret), wg), None, (shape,))[1]

            def finish(wg, tile, accs, store, *, active):
                del active

                def stored_tile():
                    for first, (value,) in family.chunks(accs):
                        store(0, value, o_gmem, (tile * rows, 0, stored, first, rows))

                pl.when(wg == 0)(stored_tile)

            family.persist(streams, (PERSISTED_TILES,), schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=((shape, jnp.float32),), interpret=interpret,
                           accumulators=(shape,), chunks=staging)

        family.scoped(scope, streams=family.streams(blocks, 2, consumers))

    # Its outputs as its operands' axes where its rows are `x`'s (`outputs.Output`), padded past them a shape.
    out = (outputs.output(jnp.float32, outputs.axis(x, 0), outputs.axis(w, 1))
           if x.shape[0] == PERSISTED_TILES * rows else
           jax.ShapeDtypeStruct((PERSISTED_TILES * rows, columns), jnp.float32))
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=consumers,
                         interpret=interpret, name="persisted", resident=resident)(x, w)


def _persisted_operands(rows: int):
    """Small integers, so every tile's product is exact in fp32 whatever its order: NumPy's (a GPU tier's
    prepare computes on no device, row 8932)."""
    rng = np.random.default_rng(2)
    depth = PERSISTED_STEPS * PERSISTED_DEPTH
    x = rng.integers(-4, 4, (PERSISTED_TILES * rows, depth)).astype(jnp.bfloat16)
    w = rng.integers(-4, 4, (depth, 128)).astype(jnp.bfloat16)
    return x, w


def _persisted_expected(x, w, rows: int) -> np.ndarray:
    """`_persisted_products`' value: each tile's rows its product, the middle tile's zeros."""
    expected = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    expected[rows:2 * rows] = 0
    return expected


def test_a_kernels_outputs_stated_as_its_operands_axes_are_stated_on_its_call():
    """An output its operands' axes state (`outputs.output`) takes their shape, and its call states the
    dimensions each descends from (`outputs.OUTPUT_DIMS`), which a compile's live buffers read; lowered for
    a B200 and, the TPU core's, interpreted."""
    from dew.nn.kernels.templates import mosaic_sm100

    family = mosaic_sm100.RINGS
    x, w = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in _persisted_operands(family.rows))
    persisted = functools.partial(_persisted_products, family=family, interpret=False)
    lowered = lowered_for(persisted, (x, w), "sm100")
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
    x, w = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in _persisted_operands(64))
    with generation.assumed(generation_name):
        families = bundles.layouts(generation_name, jnp.bfloat16, rows=rows)
    for family in families:
        lhs = jax.ShapeDtypeStruct((PERSISTED_TILES * _padded(rows, family), x.shape[1]), x.dtype)
        persisted = functools.partial(_persisted_products, family=family, interpret=False, rows=rows)
        lowered_for(persisted, (lhs, w), generation_name)


def test_the_tcgen05_persistent_walk_lowers_for_a_b200():
    """tcgen05's persistent walk lowers for a B200. Tensor memory counts as Pallas allocates it: a union
    its widest group beside each ref it does not alias (post17 flattens no union, and every tcgen05 rows
    config was refused)."""
    from dew.nn.kernels.templates import mosaic_sm100
    family = mosaic_sm100.RINGS
    x, w = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in _persisted_operands(family.rows))
    lowered_for(functools.partial(_persisted_products, family=family, interpret=False), (x, w), "sm100")
    wide, narrow, apart = (plgpu.TMEM((128, width), jnp.float32) for width in (128, 64, 32))
    columns = resources.tensor_memory_columns
    assert columns((plgpu.RefUnion(narrow, wide), apart)) == columns(wide) + columns(apart) == 160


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
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="relayed")(q, k, v, *sides)


def _relayed_operands():
    """Small integers, so `2 (q k) v` is exact in fp32 and its weights exact in bf16: NumPy's (a GPU tier's
    prepare computes on no device)."""
    rng = np.random.default_rng(3)
    return tuple(rng.integers(-2, 3, shape).astype(jnp.bfloat16)
                 for shape in ((128, 64), (64, 128), (128, 64)))


@INTERPRETS
def test_a_role_relays_scores_through_tensor_memory_into_a_product_that_reads_them_there():
    """Scores relayed through tensor memory into tcgen05's TS product: exactly `2 (q k) v`."""
    q, k, v = _relayed_operands()
    got = np.asarray(_relayed_products(q, k, v, interpret=INTERPRETED))
    weights = 2 * (np.asarray(q, np.float32) @ np.asarray(k, np.float32))
    np.testing.assert_array_equal(got, weights @ np.asarray(v, np.float32))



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
    """The keys-first relay with each query's statistic from its column (`native_column`): exactly
    `(k qᵀ - l) dO`."""
    k, q_t, statistic, do = _keys_first_operands()
    got = np.asarray(_keys_first_products(k, q_t, statistic, do, interpret=INTERPRETED))
    weights = np.asarray(k, np.float32) @ np.asarray(q_t, np.float32) - np.asarray(statistic)[None, :]
    np.testing.assert_array_equal(got, weights @ np.asarray(do, np.float32))


@pytest.mark.parametrize("relay", ["scores", "keys_first"])
def test_the_relays_through_tensor_memory_lower_for_a_b200(relay):
    """Each relay, the scores' and the keys-first one, lowers for a B200 on any host, as the GPU gate runs
    it."""
    products, operands = {"scores": (_relayed_products, _relayed_operands),
                          "keys_first": (_keys_first_products, _keys_first_operands)}[relay]
    shapes = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in operands())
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
    x, w = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in _persisted_operands(family.rows))
    with on_a_v5e():
        jax.jit(functools.partial(_persisted_products, family=family, interpret=False)).trace(x, w).lower(
            lowering_platforms=("tpu",))


@COMPILES_ON_CPU
def test_a_consumer_launched_at_each_residency_its_family_admits_raises_to_the_gates_cap_spill_free():
    """At each residency its family admits on an H100 (`RegisterModel.most`), a persistent wgmma walk's
    consumer raises (`setmaxnreg.inc`) to the gate's cap (`RegisterModel.cap`), the cap its record states,
    and its binary holds within it, spilling nothing."""
    import kernel_compile
    from fla_gdn_support import KernelCase


    with generation.assumed("sm90"):
        family = bundles.of("sm90", jnp.bfloat16)
        model = resources.register_model(family, 1, None, target=generation.gpu_target())
    x, w = (jax.ShapeDtypeStruct(each.shape, each.dtype) for each in _persisted_operands(family.rows))
    for resident in range(1, model.most + 1):
        call = functools.partial(_persisted_products, family=family, interpret=False, resident=resident)
        case = KernelCase("persisted", lambda call=call: (call, (x, w)))
        [record] = kernel_compile.compile_mosaic_kernels([case], "sm90")
        [kernel] = record["kernels"]
        cap = model.cap(resident, honored=True)
        assert (kernel["raised"], kernel["cap"], kernel["spilled"]) == (cap, cap, 0), (resident, kernel)
        assert kernel["registers"] <= cap


RELAYED = 64
"""A relayed product's depth and columns."""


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
            stores.store_rows(out_smem, out_gmem, 0, 0, jnp.int32(rows), 0, rows, copy=swizzling.coalesced,
                              widest=resources.copied_rows(RELAYED, jnp.float32))

        swizzle = resources.widest_swizzle(jnp.bfloat16, RELAYED)
        swizzling.run_scoped(scoped, swizzling.plain((rows, RELAYED), jnp.bfloat16),
                             *(swizzling.staged((RELAYED, RELAYED), jnp.bfloat16, swizzle) for _ in range(2)),
                             swizzling.plain((rows, RELAYED), jnp.bfloat16),
                             swizzling.plain((rows, RELAYED), jnp.float32))

    out = jax.ShapeDtypeStruct((rows, RELAYED), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="chained")(a, b, c)


LANDED = 64
"""A landed product's rows, depth and columns: one warpgroup's tile."""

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
            stores.store_rows(out_smem, out_gmem, 0, 0, jnp.int32(LANDED), 0, LANDED,
                              copy=swizzling.coalesced, widest=resources.copied_rows(LANDED, jnp.float32))

        swizzle = resources.widest_swizzle(jnp.bfloat16, LANDED)
        swizzling.run_scoped(scoped, *(swizzling.staged(shape, jnp.bfloat16, swizzle) for _ in range(2)),
                             swizzling.plain(shape, jnp.float32), collective_axes="wg")

    out = jax.ShapeDtypeStruct((LANDED, LANDED), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="negated")(a, b)


def every_warpgroup_read_lands_its_products_on_an_h100(path: str):
    """`_negated` along each read path on an H100: exactly `-(a @ b)` over small integers (row 4346)."""
    rng = np.random.default_rng(7)
    a, b = (rng.integers(-2, 3, (LANDED, LANDED)).astype(jnp.bfloat16) for _ in range(2))
    expected = -(np.asarray(a, np.float32) @ np.asarray(b, np.float32))
    negated = ahead_arm(jax.jit(functools.partial(_negated, path=path, interpret=False)),
                        f"a warpgroup read's negated products: {path}")
    np.testing.assert_array_equal(np.asarray(negated(a, b)), expected)


@INTERPRETS
@pytest.mark.parametrize("path", READS)
def test_every_warpgroup_read_path_gives_the_products_value(path):
    """Each warpgroup accumulator read path negates `a @ b` exactly; on an H100,
    `every_warpgroup_read_lands_its_products_on_an_h100`."""
    keys = jax.random.split(jax.random.key(7))
    a, b = (jax.random.randint(key, (LANDED, LANDED), -2, 3).astype(jnp.bfloat16) for key in keys)
    np.testing.assert_array_equal(np.asarray(_negated(a, b, path=path, interpret=True)),
                                  -(np.asarray(a, np.float32) @ np.asarray(b, np.float32)))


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
    shapes = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (a, b, c))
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
    rows, count, widest = a.shape[0], bounds.shape[0] + 1, resources.copied_rows(RELAYED, jnp.float32)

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
                stores.store_rows(out, out_gmem.at[index], 0, 0, jnp.int32(rows), 0, rows,
                                  copy=swizzling.coalesced, widest=widest)

        staged = (swizzling.staged(shape, jnp.bfloat16, resources.widest_swizzle(jnp.bfloat16, RELAYED))
                  for shape in ((rows, RELAYED), (RELAYED, RELAYED)))
        swizzling.run_scoped(scoped, *staged,
                             *(swizzling.plain((rows, RELAYED), jnp.float32) for _ in range(count)))

    out = jax.ShapeDtypeStruct((count, rows, RELAYED), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="bounded")(a, b, c, bounds)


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


@pytest.mark.parametrize("m_warps", BOUND_WARPS)
def test_mma_sync_products_within_a_row_bound_keep_the_accumulator_past_it(m_warps):
    """mma.sync's products bounded at a tile's rows (`Issuer.bounded`: a ragged group's last tile) issue
    the 16-row blocks before the bound alone, keeping a nonzero accumulator's rest: two run-time bounds in a
    trace and a constant one a jitted helper carries (rows 7091, 12108, 12109); exact on a GPU in
    `test_gpu_gemm`'s toolkit flow."""
    if here() != "cpu":
        pytest.skip(f"interpreted and lowered on a CPU, not on this {here()}")
    family, (a, b, c), expected = _bound_operands(m_warps)
    run = jax.jit(_bounded, static_argnames=("family", "interpret"))
    for (bounds, constant), held in zip(_BOUND_CASES, expected, strict=True):
        with generation.assumed("sm80"):
            found = run(a, b, c, np.asarray(bounds, np.int32), family=family.bounded(constant),
                        interpret=INTERPRETED)
        np.testing.assert_array_equal(np.asarray(found), held)
    shapes = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (a, b, c, np.zeros(2, np.int32)))
    lowered_for(functools.partial(run, family=family, interpret=False), shapes, "sm80")


def mma_sync_products_within_a_row_bound_on_a_gpu(m_warps):
    """The bounded products exact on a GPU, every bound's arm called before any is judged so a prepare's
    zeros reach each (row 10697)."""
    family, (a, b, c), expected = _bound_operands(m_warps)
    got = []
    for bounds, constant in _BOUND_CASES:
        native = jax.jit(functools.partial(_bounded, family=family.bounded(constant), interpret=False))
        got.append(ahead_arm(native, f"bounded products: {m_warps} warps at {constant}")(
            a, b, c, np.asarray(bounds, np.int32)))
    for found, held in zip(got, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(found), held)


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
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="converted")(codes, scale)


def _codes(dtype):
    """Codes of `dtype` and per-row power-of-two scales, so each converted value is exact in bf16: NumPy's."""
    rng = np.random.default_rng(6)
    codes = rng.integers(-8, 8, CODES).astype(dtype)
    # ldexp is exact where a GPU's exp2 is not.
    return codes, np.ldexp(np.ones((CODES[0],), np.float32), rng.integers(-3, 4, (CODES[0],)))


QUANTIZED = (jnp.int8, jnp.float8_e4m3fn)
"""A quantized stage's code dtypes, each converted in registers on every GPU (`mosaic.converts`: FP8 by
hardware from sm_89, by `bits.decoded` before)."""


def _quantized(dtype, scaled: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`_codes` of `dtype` and the bf16 tile they convert into, `codes * scale` (each row's scale where
    `scaled`)."""
    codes, scale = _codes(dtype)
    return codes, scale, np.asarray(codes, np.float32) * (np.asarray(scale)[:, None] if scaled else 1)


@pytest.mark.parametrize("scaled", [True, False], ids=["scaled", "unscaled"])
@pytest.mark.parametrize("dtype", QUANTIZED)
@pytest.mark.parametrize("generation_name", gate_generations())
def test_a_quantized_stage_converts_into_the_tile_its_products_read(generation_name, dtype, scaled):
    """Int8 and e4m3 codes converted into a bf16 tile, each row scaled in fp32: exactly `codes * scale`
    interpreted, and lowered and compiled for the generation here; natively in `test_gpu_gemm`'s toolkit
    flow (row 9003)."""
    if here() != "cpu":
        pytest.skip(f"converts interpreted on a CPU, not on this {here()}")
    codes, scale, expected = _quantized(dtype, scaled)
    with generation.assumed(generation_name):
        converted = _converted(codes, scale, generation_name=generation_name, interpret=INTERPRETED,
                               scaled=scaled)
    np.testing.assert_array_equal(np.asarray(converted, np.float32), expected)
    # Compiled for the device on any host, its PTX through ptxas (a process of the device's capability,
    # `compile_mosaic_kernels`): an integer conversion's fold into sm_90's packed int8-to-bf16 assembly
    # fails there, not in the lowering.
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    shapes = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (codes, scale)]
    compiled = functools.partial(_converted, generation_name=generation_name, interpret=False, scaled=scaled)
    found = compile_mosaic_kernels([KernelCase("converted", lambda: (compiled, shapes))], generation_name)
    assert not mosaic_failures(found), mosaic_failures(found)


def a_quantized_stage_converts_natively(generation_name, dtype, scaled):
    """The quantized stage natively on a GPU of the generation, exactly `codes * scale`; another GPU runs
    none of it, as older generations' arms would share its labels."""
    if here() != generation_name:
        pytest.skip(f"converts natively on a {generation_name} GPU, not on this {here()}")
    codes, scale, expected = _quantized(dtype, scaled)
    native = jax.jit(functools.partial(_converted, generation_name=generation_name, interpret=False,
                                       scaled=scaled))
    converted = ahead_arm(native, f"a {jnp.dtype(dtype).name} stage: scaled {scaled}")(codes, scale)
    np.testing.assert_array_equal(np.asarray(converted, np.float32), expected)

CHUNK_DEPTH = 64


def _chunks_products(x, w, *, interpret):
    """`x @ w` on tcgen05's chunks from one walk step's slots: from shared memory (`product`), `x` from
    registers staged into the issuer's tile (`registers_product`), and into a sum the walk carries in
    registers (`register_products`)."""
    from dew.nn.kernels.templates import mosaic_sm100
    family = mosaic_sm100.CHUNKS
    rows, columns = family.rows, w.shape[1]

    def body(x_gmem, w_gmem, ss_gmem, staged_gmem, carried_gmem):
        allocated = family.streams({'x': ((rows, CHUNK_DEPTH), jnp.bfloat16),
                                    'w': ((CHUNK_DEPTH, columns), jnp.bfloat16)}, 2, 1)

        def scope(*, streams):
            rings = family.opened(streams)
            views = {'x': (x_gmem, lambda j: (0, j)), 'w': (w_gmem, lambda j: (j, 0))}

            def step(index, slots, carry, accumulators):
                del index
                held, ones = family.tile_of(slots['x']), jnp.ones((rows, columns), jnp.float32)
                ss_gmem[...] = family.product(slots['x'], slots['w'], (rows, columns))
                staged_gmem[...] = family.registers_product(held, slots['w'])
                carried_gmem[...] = family.register_products(ones, (held,), slots['w'])
                return carry, accumulators

            family.scheduled(1, lambda wg: family.walk(rings, ((step, 0, 1),), None, (), interpret),
                              lambda: family.stream(rings, views, 0, 1))

        # The issuer's scratch, its staged left operand's tile among it (`Family.scoped`'s `products`).
        family.scoped(scope, streams=allocated, products=(1, (columns,), ((CHUNK_DEPTH, jnp.bfloat16),)))

    out = jax.ShapeDtypeStruct((rows, columns), jnp.float32)
    return family.kernel(body, out_type=(out, out, out), grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="chunks_left")(x, w)


def _kept_sums(x, w, *, interpret):
    """`3 + sum_j x_j @ w_j` and `5 + sum_j 2 x_j @ w_j` over a walk on tcgen05's chunks, each sum kept in
    its own accumulator of tensor memory (`accumulated`), each step's register product added in place."""
    from dew.nn.kernels.templates import mosaic_sm100
    family = mosaic_sm100.CHUNKS
    rows, columns = family.rows, w.shape[1]
    steps = x.shape[1] // CHUNK_DEPTH

    def body(x_gmem, w_gmem, out_gmem, twice_gmem):
        allocated = family.streams({'x': ((rows, CHUNK_DEPTH), jnp.bfloat16),
                                    'w': ((CHUNK_DEPTH, columns), jnp.bfloat16)}, 2, 1)

        def scope(*, streams):
            rings = family.opened(streams)
            views = {'x': (x_gmem, lambda j: (0, j)), 'w': (w_gmem, lambda j: (j, 0))}

            def step(index, slots, carry, accumulators):
                del index
                held = family.tile_of(slots['x'])
                return carry, (family.register_products(accumulators[0], (held,), slots['w']),
                               family.register_products(accumulators[1], (held * 2,), slots['w']))

            def walked(wg):
                del wg
                _, (sums, twice) = family.walk(rings, ((step, 0, steps),), None, ((rows, columns),) * 2,
                                               interpret, initial=(family.zeros((rows, columns)) + 3.0,
                                                                   family.zeros((rows, columns)) + 5.0))
                out_gmem[...] = sums
                twice_gmem[...] = twice

            family.scheduled(1, walked, lambda: family.stream(rings, views, 0, steps))

        family.scoped(scope, streams=allocated,
                      products=(1, (), ((CHUNK_DEPTH, jnp.bfloat16),), (), (columns, columns)))

    out = jax.ShapeDtypeStruct((rows, columns), jnp.float32)
    return family.kernel(body, out_type=(out, out), grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="chunks_kept")(x, w)


def _stepped_once(family, rings, step, outs, shape, interpret):
    """A consumer's walk of `rings` for one `step` from a fresh accumulator of `shape` an output of `outs`,
    each sum stored into its output."""
    def walked(wg):
        del wg
        found, _ = family.walk(rings, ((step, 0, 1),), (family.zeros(shape),) * len(outs), (), interpret)
        for out_gmem, value in zip(outs, found, strict=True):
            out_gmem[...] = value

    return walked


def _summed_together(x, w, *, interpret, awaiting: bool = False):
    """`x_0 @ w_0`, `x_1 @ w_1` and `x_0 @ w_1` on tcgen05's chunks summed together in one step
    (`summed_together`): each into its own accumulator, one commit and one wait for all. `awaiting`, the
    last group adds a value into its accumulator, awaiting its own products (`added_into`)."""
    from dew.nn.kernels.templates import mosaic_sm100
    family = mosaic_sm100.CHUNKS
    rows, columns = family.rows, w.shape[1]

    def body(x_gmem, w_gmem, *outs):
        blocks = dict.fromkeys(('x0', 'x1'), ((rows, CHUNK_DEPTH), jnp.bfloat16))
        blocks |= dict.fromkeys(('w0', 'w1'), ((CHUNK_DEPTH, columns), jnp.bfloat16))

        def scope(*, streams):
            rings = family.opened(streams)
            views = {f'x{k}': (x_gmem, lambda j, k=k: (0, k)) for k in range(2)}
            views |= {f'w{k}': (w_gmem, lambda j, k=k: (k, 0)) for k in range(2)}

            def step(index, slots, carry, accumulators):
                del index, carry
                # Every slot awaited first, so the step's only waits after its first product are the groups'.
                slots.acquire_all()
                pairs = (('x0', 'w0'), ('x1', 'w1'), ('x0', 'w1'))
                issues = [lambda acc, x=x, w=w: family.products(acc, slots[x], slots[w]) for x, w in pairs]
                if awaiting:
                    issues[-1] = lambda acc: family.added_into(family.products(acc, slots['x0'], slots['w1']),
                                                               jnp.zeros((rows, columns), jnp.float32),
                                                               interpret=False)
                readers = family.summed_together(((rows, columns),) * 3, tuple(issues))
                return tuple(read() for read in readers), accumulators

            family.scheduled(1, _stepped_once(family, rings, step, outs, (rows, columns), interpret),
                             lambda: family.stream(rings, views, 0, 1))

        family.scoped(scope, streams=family.streams(blocks, 2, 1),
                      products=(1, (), (), (), (), (columns,) * 3))

    out = jax.ShapeDtypeStruct((rows, columns), jnp.float32)
    return family.kernel(body, out_type=(out, out, out), grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="chunks_together")(x, w)


@INTERPRETS
def test_groups_summed_together_in_tcgen05s_tensor_memory_are_each_its_own_sum():
    """Interpreted: on tcgen05's chunks, three groups of one width summed together (`summed_together`: each
    its own accumulator, one commit and one wait for all) are exactly each group's product, none another's."""
    keys = jax.random.split(jax.random.key(5))
    x = jax.random.randint(keys[0], (64, 2 * CHUNK_DEPTH), -4, 4).astype(jnp.bfloat16)
    w = jax.random.randint(keys[1], (2 * CHUNK_DEPTH, 128), -4, 4).astype(jnp.bfloat16)
    first, second, crossed = (np.asarray(out) for out in _summed_together(x, w, interpret=INTERPRETED))
    x32, w32 = np.asarray(x, np.float32), np.asarray(w, np.float32)
    np.testing.assert_array_equal(first, x32[:, :CHUNK_DEPTH] @ w32[:CHUNK_DEPTH])
    np.testing.assert_array_equal(second, x32[:, CHUNK_DEPTH:] @ w32[CHUNK_DEPTH:])
    np.testing.assert_array_equal(crossed, x32[:, :CHUNK_DEPTH] @ w32[CHUNK_DEPTH:])


def test_groups_summed_together_on_tcgen05_issue_every_product_before_one_commit_and_wait():
    """Groups summed together issue every product before their one commit and one wait, so no group's wait
    stands between another's issue and its own."""
    x = jax.ShapeDtypeStruct((64, 2 * CHUNK_DEPTH), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((2 * CHUNK_DEPTH, 128), jnp.bfloat16)
    with generation.assumed("sm100"):
        traced = jax.make_jaxpr(lambda x, w: _summed_together(x, w, interpret=False))(x, w)
    order = [equation.primitive.name for equation in equations(traced.jaxpr)
             if equation.primitive.name in ("tcgen05_mma", "tcgen05_commit_arrive", "barrier_wait")]
    first = order.index("tcgen05_mma")
    issued = [index for index, name in enumerate(order) if name == "tcgen05_mma"]
    assert len(issued) == 3 and issued == list(range(first, first + 3)), order
    assert order[first + 3:first + 5] == ["tcgen05_commit_arrive", "barrier_wait"], order


def _staged_together(x, w, *, interpret, shared: bool):
    """`x_0 @ w_0` and `2 x_0 @ w_0` on tcgen05 summed together by one issuer
    (`operands.Issuer.summed_together`), each register left operand staged into a shared tile, one for
    both where `shared`, in the program's together scratch alone."""
    from dew.nn.kernels.templates import mosaic_sm100, operands
    family = mosaic_sm100.CHUNKS
    rows, columns = family.rows, w.shape[1]
    call = _Call(family, interpret)

    def body(x_gmem, w_gmem, *outs):
        blocks = {'x': ((rows, CHUNK_DEPTH), jnp.bfloat16), 'w': ((CHUNK_DEPTH, columns), jnp.bfloat16)}

        def scope(staging, other, *, streams):
            rings = family.opened(streams)
            views = {'x': (x_gmem, lambda j: (0, 0)), 'w': (w_gmem, lambda j: (0, 0))}

            def step(index, slots, carry, accumulators):
                del index, carry
                slots.acquire_all()
                held, right = family.tile_of(slots['x']), operands.Parts((slots['w'],), jnp.bfloat16)
                issuer = operands.Issuer(call, {"left": (staging,), "twice": (staging if shared else other,)})
                readers = issuer.summed_together([[("left", held, right)], [("twice", held * 2, right)]])
                return tuple(read() for read in readers), accumulators

            family.scheduled(1, _stepped_once(family, rings, step, outs, (rows, columns), interpret),
                             lambda: family.stream(rings, views, 0, 1))

        tile = plgpu.SMEM((rows, CHUNK_DEPTH), jnp.bfloat16)
        family.scoped(scope, tile, tile, streams=family.streams(blocks, 2, 1),
                      products=(1, (), (), (), (), (columns,) * 2))

    out = jax.ShapeDtypeStruct((rows, columns), jnp.float32)
    return family.kernel(body, out_type=(out, out), grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="staged_together")(x, w)


@pytest.mark.parametrize("shared", [True, False], ids=["one tile", "a tile each"])
def test_groups_summed_together_stage_no_operand_into_a_tile_a_product_in_flight_reads(shared):
    """No staging stands between a summed-together product's issue and the wait retiring it: a tcgen05
    product reads its operands until its commit's barrier, so a group staged while another's is in flight
    overwrites that operand."""
    x = jax.ShapeDtypeStruct((64, CHUNK_DEPTH), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((CHUNK_DEPTH, 128), jnp.bfloat16)
    with generation.assumed("sm100"):
        traced = jax.make_jaxpr(lambda x, w: _staged_together(x, w, interpret=False, shared=shared))(x, w)
    order = [equation.primitive.name if equation.primitive.name != "swap" else "staged"
             for equation in equations(traced.jaxpr)
             if equation.primitive.name in ("tcgen05_mma", "barrier_wait")
             or (equation.primitive.name == "swap"
                 and getattr(equation.invars[0].aval, "memory_space", None) == plgpu.SMEM)]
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
    x = jax.ShapeDtypeStruct((64, 2 * CHUNK_DEPTH), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((2 * CHUNK_DEPTH, 128), jnp.bfloat16)
    with generation.assumed("sm100"), pytest.raises(ValueError):
        jax.make_jaxpr(lambda x, w: _summed_together(x, w, interpret=False, awaiting=True))(x, w)


@INTERPRETS
def test_a_walks_sums_kept_in_tcgen05s_tensor_memory_are_its_products_onto_its_initial_value():
    """Two sums kept in tcgen05's tensor memory across a walk (`Issuer.accumulated`), none read before its
    end, are exactly each initial value plus its products."""
    keys = jax.random.split(jax.random.key(4))
    x = jax.random.randint(keys[0], (64, 3 * CHUNK_DEPTH), -4, 4).astype(jnp.bfloat16)
    w = jax.random.randint(keys[1], (3 * CHUNK_DEPTH, 128), -4, 4).astype(jnp.bfloat16)
    sums, twice = (np.asarray(out) for out in _kept_sums(x, w, interpret=INTERPRETED))
    product_ = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
    np.testing.assert_array_equal(sums, 3 + product_)
    np.testing.assert_array_equal(twice, 5 + 2 * product_)


@INTERPRETS
def test_a_register_left_product_on_tcgen05s_chunks_is_its_shared_memory_product():
    """On tcgen05's chunks, which take no register left operand, a register value staged into the issuer's
    tile gives exactly its shared-memory product, alone and into a carried sum."""
    keys = jax.random.split(jax.random.key(3))
    x = jax.random.randint(keys[0], (64, CHUNK_DEPTH), -4, 4).astype(jnp.bfloat16)
    w = jax.random.randint(keys[1], (CHUNK_DEPTH, 128), -4, 4).astype(jnp.bfloat16)
    ss, staged, carried = (np.asarray(out) for out in _chunks_products(x, w, interpret=INTERPRETED))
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
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="walked_once")(x, w)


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
    """A once stream, its index map moving with the step, read by every step on each way a family holds one
    (`fed.ConsumerFed.taken_once`, a TPU core's `folded`): exactly its block times every step's. With a
    prologue its read is added to every row (row 6657; base review 584d4776f F1: a prologue no step read
    held only the emitted order); `all_once` rotates no ring. On the host's CPU. (mma.sync refuses a once
    stream, `test_a_cp_async_walk_refuses_a_once_stream`.)"""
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
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="released_walk")(x, w)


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
another tile's store may still read (base review 68e1f210f F3)."""


def test_a_share_storing_no_rows_stages_no_chunk_between_stored_tiles():
    """A share storing no rows is staged nothing by `stores.staged_chunks`: no race named, the output the
    other tiles'. The race staging it anyway makes is the protocol checker's (base review 5028c8148 F2)."""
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
    """Through the group-aware protocol checker, a skipped share writes no buffer and issues no group, every
    interleaving holding; staged anyway, its chunks write with no group, so a wait counted in groups lets
    a buffer be rewritten under a store, which the interpreter, ignoring commits, missed (base review
    3150e8dfc F6)."""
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
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=interpret, name="padded_loaded")(x)


@pytest.mark.parametrize(("generation_name", "slot_rows"), [("sm80", 16), ("sm90", 64)],
                         ids=["sm80", "sm90"])
def test_a_family_loads_shorter_rows_zero_filled(generation_name, slot_rows):
    """`Family.loaded` accepts a view shorter than its swizzled ref (`pads_loaded`) and zero-fills past it:
    exact interpreted, and spill-free under ptxas on sm80 and sm90."""
    if here() != "cpu":
        pytest.skip(f"interpreted and compiled off-GPU on a CPU, not on this {here()}")
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    rng = np.random.default_rng(11)
    src = rng.integers(1, 8, (5, 64)).astype(jnp.bfloat16)
    expected = np.pad(np.asarray(src, np.float32), ((0, slot_rows - src.shape[0]), (0, 0)))
    with generation.assumed(generation_name):
        got = _padded_loaded(src, generation_name=generation_name, slot_rows=slot_rows, interpret=INTERPRETED)
    np.testing.assert_array_equal(np.asarray(got, np.float32), expected)
    shape = [jax.ShapeDtypeStruct(src.shape, src.dtype)]
    compiled = functools.partial(_padded_loaded, generation_name=generation_name, slot_rows=slot_rows,
                                 interpret=False)
    found = compile_mosaic_kernels([KernelCase(f"padded-loaded-{generation_name}",
                                               lambda: (compiled, shape))], generation_name)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
