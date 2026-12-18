"""The Mosaic GPU toolkit's ring protocol model-checked (`ring_protocol`): the sm90 ring family's persistent
walk (`ring_family.RingFamily.persist`: its producer's loads at a counter running across tiles, its drains,
its consumers' walks with their slots acquired and released, a step's products in flight or not, a rotation
unrolled or a step a trip) and the tcgen05 family's over a gathered ring (its load warps' gathers, its product
warp's commits), traced as the toolkit builds it and explored over every interleaving, within the bounds
below: no deadlock, no aliased parity, no early arrival, no read before its write lands, no overwrite before
its read. And the checker catches each class it names: a flipped parity, a missing arrival, an early release,
each a counterexample trace."""


import functools

import jax
import jax.numpy as jnp
import pytest
import ring_protocol
from gathered_walks import gathered_kernel, tile_value
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from ring_protocol import Event, Violation, _Splat, explore, programs
from test_mosaic_toolkit import _multiplying

from dew.nn.kernels import generation
from dew.nn.kernels.templates import mosaic, mosaic_sm90, mosaic_sm100, rings, swizzling

BLOCK = (64, 64)


STREAMS = ("a", "b")
"""The streams a two-ring walk reads, each step a slot of each (a GEMM's operands), drained together
(`rings.drain`)."""


class _Rewriting(mosaic_sm90.Wgmma):
    """The wgmma family with its producer rewriting a step's slots behind its loads
    (`mosaic.Family.rewrite_producer`), as a launch choosing the rewrite runs it."""

    rewrite_producer = 120


REWRITING = _Rewriting()


REWRITTEN_CASES = [
    case for case in ring_protocol.configurations(
        stages=(1, 2, 3, 4), consumers=(1, 2), tiles=((3,), (2, 0, 3)), in_flight=(0, 1),
        unrolled=(False, True))
    if case["in_flight"] < case["stages"]]
"""A rewritten ring's configurations: its producer's lag (its slots less two) none, one and two."""


def _rewriting(family, names: tuple, wg, consumers: int, *, fenced: bool):
    """A walk's step that rewrites consumer `wg`'s rows of its first stream's slots a step ahead
    (`Slots.opened` at its range's first step, `Slots.following` where more follow, each write published by
    `plgpu.commit_smem` where `fenced`) and multiplies its own rows of its own slot (`Slots.own`) by its
    second stream's slot into its one accumulator."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    rows = BLOCK[0] // consumers
    mine = pl.ds(wg * rows, rows)

    def rewrite(slot) -> None:
        slot[mine, :] = slot[mine, :] * 2
        if fenced:
            plgpu.commit_smem()

    def step(index, slots, carry, accumulators):
        del index
        (acc,) = accumulators
        left = names[0]
        pl.when(slots.first)(lambda: rewrite(slots.opened(left)))
        acc = family.products(acc, slots.own(left).at[mine, :], slots[names[1]])
        pl.when(slots.more)(lambda: rewrite(slots.following(left)))
        return carry, (acc,)

    return step


@functools.cache
def walked(stages: int, consumers: int, tiles: tuple, in_flight: int, unrolled: bool,
           streams: tuple = STREAMS, products: bool = False, rewritten: bool = False,
           ahead: bool = False, fenced: bool = True, deferred: bool = False, depths: tuple = (),
           logits: bool = False):
    """Trace a persistent walk with plain reads, warpgroup products or a deferred product.
    Either the producer rewrites its slots behind the loads or consumers rewrite a step ahead."""
    family = REWRITING if rewritten else mosaic_sm90.WGMMA
    starts = [sum(tiles[:index]) for index in range(len(tiles))]
    names = streams

    def body(x_gmem, out_gmem):
        def scope(*, streams):
            def schedule(index):
                tile = index[0]
                steps = tile_value(tile, tiles)
                view = (x_gmem, lambda step: (tile_value(tile, starts) + step, 0))
                held = {"o": (x_gmem, lambda _: (tile, 0))} if logits else {}
                return steps > 0, steps, dict.fromkeys(names, view), tile, held

            def issue(wg, tile, walk, *, active):
                def step(index, slots, carry, accumulators):
                    for name in names:
                        slots[name][0, 0]
                    return carry, accumulators

                if logits:
                    held = walk.once()

                    def score(index, slots, carry, accumulators):
                        # The walk acquires the once stream before the first step.
                        family.scored(LOGITS, held["o"], index, slots, BLOCK, pending=in_flight)
                        return carry, (family.products(accumulators[0], held["o"], slots["b"]),)

                    family.ahead_scoped(BLOCK, lambda: walk(score, None, (BLOCK,), products=(LOGITS,)))
                    return
                stepped = _multiplying(family, *names[:2], interpret=False) if products else step
                shapes = (BLOCK,) if products else ()
                if ahead:
                    stepped = _rewriting(family, names, wg, consumers, fenced=fenced)
                    shapes = ((BLOCK[0] // consumers, BLOCK[1]),)
                    walk(stepped, None, shapes, reads_ahead=names[:1])
                    return
                if deferred:
                    def stepped(index, slots, carry, accumulators):
                        del index
                        fresh, summed = accumulators
                        fresh = family.products(fresh, slots[names[0]], slots[names[1]], accumulate=False)
                        summed = family.products(summed, slots[names[0]], slots.previous(names[-1]))
                        family.read(fresh, pending=1)
                        return carry, (fresh, summed)

                    def drain(slots, carry, accumulators):
                        # No stream's slot of its own past the walk's last step: the last step's alone.
                        fresh, summed = accumulators
                        before = slots.previous(names[-1])
                        return carry, (fresh, family.products(summed, before, before))

                    walk(stepped, None, (BLOCK, BLOCK), deferred=(names[-1],), drain=drain)
                    return
                walk(stepped, None, shapes)

            def prepared(tile, index, slots):
                del tile, index
                for name in names:
                    slots[name][0, 0] = slots[name][0, 0] + 1

            family.persist(streams["walked"], (len(tiles),), schedule, issue, lambda *_, **__: None,
                           consumers=consumers, axis="programs", outputs=(), interpret=False,
                           in_flight=in_flight, unrolled=unrolled, once=streams.get("once"),
                           **({"prepared": prepared, "producer": REWRITING.rewrite_producer}
                              if rewritten else {}))

        block = BLOCK, jnp.bfloat16
        ringed = {"walked": family.streams(dict.fromkeys(names, block), stages, consumers,
                                            depths=dict(depths))}
        if logits:
            ringed["once"] = family.streams({"o": block}, 1, consumers)
        family.scoped(scope, streams=ringed)

    return _ring_program(family, body, consumers, max(sum(tiles), 1))


def _ring_program(family, body, consumers, steps):
    kernel = family.kernel(body, out_type=jax.ShapeDtypeStruct((8, 8), jnp.float32), grid=(1,),
                           grid_names=("programs",), consumers=consumers, interpret=False, name="ring_model")
    src = jax.ShapeDtypeStruct((steps * BLOCK[0], BLOCK[1]), jnp.bfloat16)
    return programs(kernel, src, threads=consumers + 1)


def _check_walk(case, **options):
    """Explore the actual emitted programs. Check their traffic too, so a missing stream cannot pass."""
    threads, arrivals = walked(**case, **options)
    steps = sum(case["tiles"])
    loads = len(case.get("streams", STREAMS)) * steps
    if options.get("logits"):
        loads += sum(count > 0 for count in case["tiles"])
    assert sum(event.kind == "load" for event in threads[-1]) == loads
    if options.get("rewritten"):
        assert sum(event.kind == "write" for event in threads[-1]) == loads
    assert explore(threads, arrivals) > 0


@pytest.mark.parametrize("products", [False, True], ids=["read", "products"])
@pytest.mark.parametrize("case", REWRITTEN_CASES, ids=[
    f"stages{c['stages']}-consumers{c['consumers']}-tiles{c['tiles']}-inflight{c['in_flight']}"
    f"-{'unrolled' if c['unrolled'] else 'stepped'}" for c in REWRITTEN_CASES])
def test_a_ring_its_producer_rewrites_behind_its_loads_holds_every_property_in_every_interleaving(case,
                                                                                                 products):
    """Two rings whose every step's slots the producer rewrites behind its loads (`rings.loads_rewritten`,
    step j once step j + lag is issued), its consumers waiting for each step's publish in its loads' place
    and reading its slots or taking a warpgroup product of them: every interleaving explored, each property
    held (no read before the rewrite's write lands, no refill before it is read), the producer loading and
    rewriting every step."""
    _check_walk(case, rewritten=True, products=products)


@pytest.mark.parametrize(("chunks", "buffers", "waits"), [(4, 3, 2), (3, 3, 3), (8, 3, 7)],
                         ids=["4-over-3", "3-over-3", "8-over-3"])
def test_an_add_waits_only_where_a_store_still_in_flight_may_read_its_buffer(chunks, buffers, waits):
    """Two adds into device memory one after another through one stage of `buffers` buffers, each `chunks`
    chunks wide (`RingFamily.added`: a tile's dQ, its staging rewritten by the next tile's): each add waits
    `waits` times, none where no store in flight could exceed the wait's count (four chunks over three
    buffers: at its first and fourth), and every interleaving holds every property, no buffer written while
    a store reads it, the second add's first chunks among them where the first add's last stores still
    read their buffers (three over three)."""
    family = mosaic_sm90.WGMMA
    out = jax.ShapeDtypeStruct((64, 64 * chunks), jnp.float32)

    def body(out_ref, stage):
        for tile in range(2):
            family.added(jnp.full(out.shape, tile + 1.0, out.dtype), out_ref, interpret=False, smem=stage)
        plgpu.wait_smem_to_gmem(0)

    kernel = plgpu.kernel(body, out_type=out, scratch_types=[plgpu.SMEM((buffers, 64, 64), jnp.float32)])
    threads, arrivals = programs(kernel, threads=1)
    assert sum(event.kind == "store_wait" for event in threads[0]) == 2 * waits + 1
    assert explore(threads, arrivals) > 0


DEEPER = [{**case, "depths": (("b", shallow),)} for case in REWRITTEN_CASES
    for shallow in (1, 2) if case["stages"] % shallow == 0 and case["in_flight"] < shallow < case["stages"]]
"""Two rings of two depths in one walk: the first `stages` deep, the second as deep as its depth (one, or
two where the first's slots are four), a divisor of the first's (`rings.rotation`), fewer steps' products in
flight past a step than the shallower's slots."""


def _deeper_id(case: dict) -> str:
    stepping = 'unrolled' if case['unrolled'] else 'stepped'
    return (f"stages{case['stages']}-b{case['depths'][0][1]}-consumers{case['consumers']}"
            f"-tiles{case['tiles']}-inflight{case['in_flight']}-{stepping}")


@pytest.mark.parametrize("products", [False, True], ids=["read", "products"])
@pytest.mark.parametrize("case", DEEPER, ids=[_deeper_id(c) for c in DEEPER])
def test_a_walk_over_rings_of_two_depths_holds_every_property_in_every_interleaving(case, products):
    """A walk over two rings, the second shallower (`Family.streams`' `depths`: an attention backward's
    gradients' cotangents one deep beside its queries two), each consumer reading its slot of each or taking
    a warpgroup product of them and each ring turned at its own depth (`rings.Turn.within`), its producer
    loading each at its own: every interleaving explored, each property held (no read before its load lands,
    no refill before every consumer has read it), the producer loading every step of each."""
    _check_walk(case, products=products)


HELD_TWO = [case for case in REWRITTEN_CASES if case["stages"] == 4 and not case["in_flight"]]
"""A walk four deep beside two holding two steps' slots of a stream: one read ahead (the deeper) or deferred
(the shallower, two deep)."""


@pytest.mark.parametrize("form", ["ahead", "deferred"])
@pytest.mark.parametrize("case", HELD_TWO, ids=[
    f"consumers{c['consumers']}-tiles{c['tiles']}-{'unrolled' if c['unrolled'] else 'stepped'}"
    for c in HELD_TWO])
def test_a_walk_holding_two_steps_of_a_stream_over_rings_of_two_depths_holds_every_property(case, form):
    """Rings four and two deep in one walk, its consumers rewriting their rows of the deeper's next slot a
    step ahead (`reads_ahead`) or deferring a product of the shallower's slot of the step before to the next
    step (`deferred`, FlashAttention 3's PV): every interleaving explored, each property held."""
    _check_walk(case, depths=(("b", 2),), **{form: True})


def test_a_walk_deferring_a_one_deep_stream_is_refused():
    """A deferred stream's ring one deep beside a deeper one: the step's slot of it held for the next step's
    product is the one its producer refills for that step, so the walk is refused as it traces
    (`RingFamily.walk`) rather than waiting forever."""
    with pytest.raises(ValueError):
        walked(2, 1, (3,), 0, unrolled=False, depths=(("b", 1),), deferred=True)


def test_a_rewrite_published_before_its_write_is_caught():
    """The producer's first publish of a rewritten step moved before the step's writes: a consumer may read
    the slot before the rewrite lands, which the checker gives."""
    threads, arrivals = walked(3, 1, (3,), 0, unrolled=False, rewritten=True)
    producer = threads[-1]
    write = _first(producer, "write")
    publish = _first(producer, "arrive", after=write)
    reordered = list(producer)
    published = reordered.pop(publish)
    reordered.insert(write, published)
    with pytest.raises(Violation) as found:
        explore([*threads[:-1], reordered], arrivals)
    assert found.value.kind == "unordered"


REWRITTEN_AHEAD = [case for case in REWRITTEN_CASES if case["stages"] >= 2 and not case["in_flight"]]
"""A ring read a step ahead's configurations: two slots and more (the next step's beside its own), one and two
consumers each rewriting its share of the rows, no step's products in flight past it."""


@pytest.mark.parametrize("case", REWRITTEN_AHEAD, ids=[
    f"stages{c['stages']}-consumers{c['consumers']}-tiles{c['tiles']}-"
    f"{'unrolled' if c['unrolled'] else 'stepped'}" for c in REWRITTEN_AHEAD])
def test_a_ring_its_consumers_rewrite_a_step_ahead_holds_every_property_in_every_interleaving(case):
    """Each consumer rewriting its rows of the next step's slot as its own step's warpgroup product runs
    (`RingFamily.walk`'s `reads_ahead`, `Slots.following`; its own slot at its range's first step,
    `Slots.opened`), its product reading its own rows (`Slots.own`): every interleaving explored, each
    property held: no rewrite before its slot lands or after another consumer could refill it, no product
    reading rows its consumer wrote unfenced."""
    _check_walk(case, ahead=True)


def test_a_rewrite_ahead_its_product_reads_unfenced_is_caught():
    """The same walk with no fence between a consumer's rewrite and the product that reads it
    (`plgpu.commit_smem` left out): the product may read the rows as they were, which the checker gives."""
    threads, arrivals = walked(3, 1, (3,), 0, unrolled=False, ahead=True, fenced=False)
    with pytest.raises(Violation) as found:
        explore(threads, arrivals)
    assert found.value.kind == "unfenced"


LOGITS = mosaic.Product("a", "s", left="o", ahead=True)
"""A walk's product issued a step ahead of its read (`Issuer.scored`): the logits of stream `a`'s slots
against the tile's once block `o`, as an attention forward's `Q Kᵀ`."""


AHEAD_CASES = [case for case in REWRITTEN_CASES if case["stages"] in (2, 3) and not case["unrolled"]]
"""An ahead walk's configurations: two slots at least (`mosaic.ahead_stages`), its weighted product in flight
past its step or not."""


@pytest.mark.parametrize("case", AHEAD_CASES, ids=[
    f"stages{c['stages']}-consumers{c['consumers']}-tiles{c['tiles']}-inflight{c['in_flight']}"
    for c in AHEAD_CASES])
def test_a_walk_issuing_its_logits_ahead_holds_every_property_in_every_interleaving(case):
    """A walk whose logits each step reads were issued by the step before it (`Issuer.scored`), its weighted
    product kept in flight past its step or not: every interleaving explored, each property held, its
    logits' stream read a step early, its slot given back by the step that reads its product (`Slots.held`),
    the other a step later (`rings.released`), the last step's settle counting the products every run
    issues (`sure_commits`)."""
    _check_walk(case, logits=True)


DEFERRED_CASES = [dict(case, streams=("a", "b", "v")) for case in ring_protocol.configurations(
    stages=(2, 3), consumers=(1, 2), tiles=((3,), (2, 1)), in_flight=(0,), unrolled=(False,))]
"""A deferred walk's configurations: two or three slots, one or two consumers, a tile of one step among them,
no other product in flight past its step."""


@pytest.mark.parametrize("case", DEFERRED_CASES, ids=[
    f"stages{c['stages']}-consumers{c['consumers']}-tiles{c['tiles']}" for c in DEFERRED_CASES])
def test_a_walk_deferring_a_streams_products_holds_every_property_in_every_interleaving(case):
    """A walk whose step issues its last stream's product of the step before's slot (`Slots.previous`),
    the last step's drained after its walk: every interleaving explored, each property held, each slot of
    the deferred stream given back once, a step late (the last by the drain), each of the others at its own
    step."""
    _check_walk(case, deferred=True)


GATED_STEPS = 4
"""A gated deferred walk's steps (`gated_deferred`)."""


@functools.cache
def gated_deferred(stages: int):
    """One consumer's walk deferring its products of its one stream a step (`Family.walk`'s `deferred`, the
    last step's drained after it), each step reading the step before's slot (`Slots.previous`), and a
    producer loading each step past the first only once the consumer has read the step before's: a gate the
    consumer arrives at past that read, which the producer waits at before the load."""
    family = mosaic_sm90.WGMMA

    def body(x_gmem, out_gmem):
        def scope(gate, *, streams):
            opened = family.opened(streams)
            ring = opened["v"]

            def step(index, slots, carry, accumulators):
                slots.previous("v")[0, 0]

                def read() -> None:
                    plgpu.barrier_arrive(gate)

                pl.when(index > 0)(read)
                return carry, accumulators

            def drain(slots, carry, accumulators):
                slots.previous("v")[0, 0]
                return carry, accumulators

            def consumer(wg):
                del wg  # one consumer
                family.walk(opened, ((step, 0, GATED_STEPS),), None, (), interpret=False, deferred=("v",),
                            drain=drain)

            def producer():
                @pl.loop(0, GATED_STEPS)
                def _(index):
                    def gated() -> None:
                        plgpu.barrier_wait(gate, phase=index - 1)

                    pl.when(index > 0)(gated)
                    ring.load(ring.turn(index), x_gmem.at[pl.ds(index * BLOCK[0], BLOCK[0])])

                rings.drain((ring,), GATED_STEPS)

            family.scheduled(1, consumer, producer)

        family.scoped(scope, plgpu.Barrier(num_arrivals=1),
                      streams=family.streams({"v": (BLOCK, jnp.bfloat16)}, stages, 1))

    return _ring_program(family, body, 1, GATED_STEPS)


@pytest.mark.parametrize("stages", [2, 3])
def test_a_deferred_step_reads_the_step_befores_slot_waiting_for_no_load_of_its_own(stages):
    """A walk deferring its products of a stream a step reads the step before's slot before its own load
    lands, awaiting that load past the step's products (`rings.Slots.done`), the last step's slot read by
    the drain: with its producer loading each step only once the consumer has read the step before's, every
    interleaving explored ends, each property held, where a step awaiting its own load first deadlocks."""
    threads, arrivals = gated_deferred(stages)
    assert sum(event.kind == "load" for event in threads[-1]) == GATED_STEPS
    assert explore(threads, arrivals) > 0


def _first(program, kind: str, *, after: int = 0) -> int:
    return next(index for index, event in enumerate(program) if event.kind == kind and index >= after)


GATHERED = (32, 64)
"""A gathered step's block: four 8-row tiles (`swizzling.TILE_ROWS`), one more than the issuing warpgroup's
three load warps, so the first issues two (`gathered.Gathers.tiles`); its rows the product's contraction (a
kernel gradient's gathered tokens)."""


PLAIN = (128, 32)
"""The plain stream's step: the product's left operand, a tcgen05 accumulator's 128 rows over the gathered
block's rows."""


ACCUMULATOR = (128, 64)
"""A tile's accumulator in tensor memory, the plain block times the gathered one, which the walk's turns
hold."""


@functools.cache
def gathered_walk(stages: int, tiles: tuple, streams: int = 1, tiled: bool = False, live: int | None = None):
    """The tcgen05 family's persistent walk over `streams` gathered streams and a plain one the first load
    warp copies whole (`gathered_walks.gathered_kernel`, unstored), its tiles' rows `tiles`: each program,
    the epilogue warpgroup's and each of the issuing warpgroup's warps' (`ring_protocol.programs`), and the
    barriers' arrivals; its rows the tile's at every step where `tiled` (`rings.Rows.tiled`, a gathered
    product's); `live`, its steps' live rows where given (`rings.Rows.live`, a grouped tile's)."""
    starts = [sum(tiles[:index]) for index in range(len(tiles))]
    height, width = GATHERED
    names = tuple(f"x{index}" for index in range(streams))

    def views(operands, tile):
        x_gmem, table_gmem, w_gmem, _ = operands

        def rows(step):
            return rings.Rows(table_gmem, tile * height, (step,), 1, tiled=tiled,
                              live=None if live is None else jnp.int32(live))

        start = tile_value(tile, starts)
        return {**dict.fromkeys(names, (x_gmem, rows)), "w": (w_gmem, lambda step: (start + step, 0))}

    blocks = {**dict.fromkeys(names, (GATHERED, jnp.bfloat16)), "w": (PLAIN, jnp.bfloat16)}
    kernel = gathered_kernel(blocks, names, tiles, views, ACCUMULATOR, stages=stages, stored=False,
                             out=jax.ShapeDtypeStruct((8, 8), jnp.float32), name="gathered_model")
    operands = (jax.ShapeDtypeStruct((len(tiles) * height, width * max(tiles)), jnp.bfloat16),
                jax.ShapeDtypeStruct((len(tiles) * height,), jnp.int32),
                jax.ShapeDtypeStruct((max(sum(tiles), 1) * PLAIN[0], PLAIN[1]), jnp.bfloat16))
    with generation.assumed("sm100"):
        return programs(kernel, *operands, threads=2)


GATHERED_CASES = [(1, (2,)), (2, (3,)), (2, (1, 0, 2))]
"""A gathered walk's slots and each persistent tile's steps (an empty tile among them)."""


@pytest.mark.parametrize(("stages", "tiles"), GATHERED_CASES, ids=[
    f"stages{stages}-tiles{'-'.join(map(str, tiles))}" for stages, tiles in GATHERED_CASES])
def test_a_gathered_walk_over_the_load_warps_holds_every_property_in_every_interleaving(stages, tiles):
    """The tcgen05 family's walk over a gathered ring as the toolkit builds it, each step's gathers spread
    over the issuing warpgroup's load warps, the first alone arriving at the slot's load barrier expecting
    every tile's copy (`gathered.Gathers`), a plain ring beside it, the product warp's products reading both
    slots until its commit releases them: every interleaving explored, the other warps' copies landing
    before that arrival among them (the barrier's transaction count below zero, the phase complete only once
    the arrival is made and the count is back at zero), each property held: no early or missing arrival, no
    copy into a slot a product still reads."""
    threads, arrivals = gathered_walk(stages, tiles)
    assert explore(threads, arrivals) > 0


def test_a_bounded_gathered_walk_gathers_its_live_tiles_alone_in_every_interleaving():
    """Row 17329: a gathered walk whose steps hold 12 live rows of 32 (`rings.Rows.live`, a grouped decode
    tile's): its load warps gather the two tiles holding them alone (tile t warp t mod three's: the first
    and the second), the first arriving expecting those two, the third issuing none; every interleaving
    explored, each property held as the whole step's."""
    steps = 3
    threads, arrivals = gathered_walk(2, (steps,), live=12)
    assert explore(threads, arrivals) > 0
    loaders = [program for program in threads if any(event.kind in ("copy", "expect") for event in program)]
    assert [sum(event.kind == "copy" for event in program) for program in loaders] == [steps, steps]
    assert [[event.argument for event in program if event.kind == "expect"]
            for program in loaders] == [[2] * steps, []]


def test_the_gathered_programs_are_the_load_warps_own_gathers():
    """The traced programs are the gathered ring's own, a program a warp of the issuing warpgroup: each load
    warp copying its share of each step's four tiles (two, one and one: tile t warp t mod three's), the
    first alone arriving at the slot's load barrier expecting all four; the product warp's tcgen05 product
    reading each step's slot of each ring once its fill completes."""
    steps = 3
    threads, _ = gathered_walk(2, (steps,))
    assert len(threads) == 5  # the epilogue warpgroup, the issuing warpgroup's four warps
    loaders = [program for program in threads if any(event.kind == "copy" for event in program)]
    copies = [sum(event.kind == "copy" for event in program) for program in loaders]
    assert copies == [2 * steps, steps, steps]
    assert [[event.argument for event in program if event.kind == "expect"]
            for program in loaders] == [[4] * steps, [], []]
    # Each step's product reads the plain ring's slot (the first load warp's TMA load's) and the gathered one.
    [plain] = {event.at[0] for event in loaders[0] if event.kind == "load"}
    [gathered] = {event.at[0] for program in loaders for event in program if event.kind == "copy"}
    [products] = [program for program in threads if any(event.kind == "product" for event in program)]
    assert [event.argument for event in products if event.kind == "product"] == [
        ((plain, step % 2), (gathered, step % 2)) for step in range(steps)]


SCALED = ((128, 128), jnp.float8_e4m3fn)
"""A block-scaled step's operand block: 128 rows (or K-major columns) of 128 depths, FP8."""


SCALE_BLOCK = ((1, 1, *mosaic_sm100.SCALE_TILE), jnp.float8_e8m0fnu)
"""A block-scaled step's scales of 128 rows: one tile (`mosaic_sm100.scale_tiles`)."""


@functools.cache
def scaled_walk(stages: int, span: int, tiles: tuple, ragged: bool = False, columns: int = 128):
    """The tcgen05 family's persistent walk at `span` steps a scale ring's slot (`Tcgen05Rings.spanned`,
    `mosaic_sm100.ScaleRing`): FP8 rows' and matrix's rings beside their scales' rings, each step's
    block-scaled product (`Tcgen05Issuer.scaled_products`: its scale tiles copied to tensor memory, then the
    product reading them) into one accumulator, the products' commit giving back each slot, its tiles' steps
    `tiles` (each whole spans; `ragged`, any, each walk's slots its own: `mosaic.ScaleSpans.ragged`), its
    products `columns` wide (256: the matrix's scales two tiles of rows a step, its stream a step a slot,
    `Tcgen05Rings.spanned`); each program, the epilogue warpgroup's and each of the issuing warpgroup's
    warps', and the barriers' arrivals."""
    family = mosaic_sm100.RINGS.spanned(span, (mosaic_sm100.SCALE_ROWS, columns))
    family = family.ragged_spans() if ragged else family
    starts = [sum(tiles[:index]) for index in range(len(tiles))]
    wide = columns // mosaic_sm100.SCALE_ROWS
    blocks = {"rows": SCALED, "matrix": ((columns, 128), SCALED[1]), "a_scales": SCALE_BLOCK,
              "b_scales": ((wide, 1, *mosaic_sm100.SCALE_TILE), SCALE_BLOCK[1])}
    accumulator = (128, columns)

    def body(rows_gmem, matrix_gmem, a_gmem, b_gmem, out):
        del out

        def scope(*, streams):
            def schedule(index):
                tile = index[0]
                steps, start = tile_value(tile, tiles), tile_value(tile, starts)
                views = {"rows": (rows_gmem, lambda step: (0, start + step)),
                         "matrix": (matrix_gmem, lambda step: (0, start + step)),
                         **mosaic_sm100.block_scale_views(a_gmem, b_gmem, lambda step: start + step,
                                                          spans=family.scale_spans)}
                return steps > 0, steps, views, tile

            def issue(wg, tile, walk, *, active):
                del wg, tile, active

                def step(at, slots, carry, accumulators):
                    del at
                    (acc,) = accumulators
                    return carry, (family.scaled_products(
                        acc, slots["rows"], slots["matrix"].transpose((1, 0)),
                        (slots["a_scales"], slots["b_scales"])),)

                walk(step, None, (accumulator,))

            family.persist(streams, (len(tiles),), schedule, issue, lambda *_, **__: None, consumers=1,
                           axis="programs", outputs=(), interpret=False, accumulators=(accumulator,))

        family.scoped(scope, streams=family.streams(blocks, stages, 1))

    steps = max(sum(tiles), 1)
    with generation.assumed("sm100"):
        kernel = family.kernel(body, out_type=jax.ShapeDtypeStruct((8, 8), jnp.float32), grid=(1,),
                               grid_names=("programs",), consumers=1, interpret=False, name="scaled_model")
        # Spanned, each step its own axis (`mosaic_sm100.spanned_scales`), a ragged span's read past the last.
        def split(spanned: int) -> tuple:
            return (steps,) if spanned == 1 else (steps + (spanned - 1 if ragged else 0), 1)

        codes = (jax.ShapeDtypeStruct((rows, steps * 128), jnp.float8_e4m3fn) for rows in (128, columns))
        laid = ((1, "a_scales"), (wide, "b_scales"))
        scales = (jax.ShapeDtypeStruct((each, *split(family.scale_spans.at(name)), *mosaic_sm100.SCALE_TILE),
                                       jnp.float8_e8m0fnu) for each, name in laid)
        operands = (*codes, *scales)
        return programs(kernel, *operands, threads=2)


SCALED_CASES = [(2, 1, (2,), False, 128), (2, 2, (2, 2), False, 128), (3, 2, (4,), False, 128),
                (2, 4, (4,), False, 128), (4, 4, (4, 0, 4), False, 128), (2, 3, (3, 3), False, 128),
                (3, 3, (6,), False, 128), (2, 2, (3, 1, 2), True, 128), (3, 3, (2, 4, 0, 1), True, 128),
                (2, 4, (5,), True, 128), (3, 2, (4,), False, 256), (2, 2, (3, 1), True, 256)]
"""A block-scaled walk's operand slots, its scale rings' steps a slot, each persistent tile's steps (each
whole spans, an empty tile among them; a span of three, its place among a slot's steps traced where the
operand rings' slots are not whole spans of it, a constant of the unrolled rotation's where they are) and
whether its walks' slots are their own (ragged: walks of any steps, a slot cut at a walk's last step, as a
grouped kernel gradient's groups' rows set them), and its products' columns (256: two tiles of matrix scales
a step, that stream a step a slot beside the rows' spanned one)."""


@pytest.mark.parametrize(("stages", "span", "tiles", "ragged", "columns"), SCALED_CASES, ids=[
    f"stages{stages}-span{span}-tiles{'-'.join(map(str, tiles))}{'-ragged' if ragged else ''}-n{columns}"
    for stages, span, tiles, ragged, columns in SCALED_CASES])
def test_a_block_scaled_walk_of_spanned_scale_rings_holds_every_property_in_every_interleaving(
        stages, span, tiles, ragged, columns):
    """Row 16429: the tcgen05 family's block-scaled walk as the toolkit builds it, its scale rings holding
    `span` steps a slot (`mosaic_sm100.ScaleRing`): each slot's scale tiles one copy a stream at its first
    step, awaited there, each step's tiles copied into the step's tensor memory and read by its product, the
    slot given back by the commit after its last step's product; every interleaving explored, each property
    held: no copy into a slot (or a step's tensor memory) a product or scale copy still reads, no early or
    missing arrival, every slot's last release seen by the producer's drain. Each slot is one copy of its
    span's steps; ragged, each walk's whole spans and a cut one past them, its last given back at its last
    step; a stream of two tiles of rows a step (a 256-column product's matrix scales) a step a slot."""
    threads, arrivals = scaled_walk(stages, span, tiles, ragged, columns)
    spans = (span, span if columns == mosaic_sm100.SCALE_ROWS else 1)
    slots = sum(-(-each // spanned) for spanned in spans for each in tiles)
    loads = sum(event.kind == "load" for program in threads for event in program)
    assert loads == 2 * sum(tiles) + slots
    assert explore(threads, arrivals) > 0


@pytest.mark.parametrize("early", [True, False], ids=["early-commit", "early-write"])
def test_a_slots_release_must_follow_its_product_and_land_before_its_overwrite(early):
    """Move the product's commit before its issue, or overwrite its slot just after issuing
    the commit. In either case a refill can race a product still reading its slot."""
    threads, arrivals = gathered_walk(1, (2,))
    [at] = [index for index, program in enumerate(threads)
            if any(event.kind == "product" for event in program)]
    program = threads[at].copy()
    product = _first(program, "product")
    release = _first(program, "committed", after=product + 1)
    if early:
        program.insert(release, program.pop(product))
    else:
        program.insert(release + 1, Event("write", program[product].argument[0]))
    with pytest.raises(Violation):
        explore([*threads[:at], program, *threads[at + 1:]], arrivals)



def test_the_load_warps_read_each_steps_entries_a_step_ahead():
    """The gathered walk's load warps (`gathered.Held`): at each step but a tile's last, every loader fills
    the next step's entries of its own tiles into the parity its counter's next takes, after its gathers;
    at each step it awaits its fills (`fill_wait`) and reads its tiles' entries from the parity they were
    filled into, before its gathers, a tile's first step filling its own first."""
    steps = 3
    threads, _ = gathered_walk(2, (steps,))
    loaders = [program for program in threads if any(event.kind == "copy" for event in program)]
    for program in loaders:
        kinds = [event.kind for event in program if event.kind in ("fill", "fill_wait", "read", "copy")]
        tiles = sum(kind == "copy" for kind in kinds) // steps
        assert kinds == ["fill", "fill_wait", "read", *(["copy"] * tiles)] * steps, kinds
        fills = [event.at[1] for event in program if event.kind == "fill"]
        reads = [event.at[1] for event in program if event.kind == "read"]
        assert fills == reads and fills[0] != fills[1], (fills, reads)


def _other_parity(self, row):
    """`gathered.Held.entry` mutated: row `row`'s entry from the other step's half of the entries."""
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith, memref

    from dew.nn.kernels.templates import gathered

    index = ir.IndexType.get()
    other = arith.subi(gathered.mgpu_utils.c(1, ir.IntegerType.get_signless(32)), self.parity)
    return memref.load(self.entries, [arith.index_cast(index, other), arith.index_cast(index, row)])


def _other_half_filled(filled):
    """`gathered.filled` mutated: its copies' destination the other step's half of the entries."""
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith

    from dew.nn.kernels.templates import gathered

    def mutated(entries, table, parity, share, last=None):
        other = arith.subi(gathered.mgpu_utils.c(1, ir.IntegerType.get_signless(32)), parity)
        return filled(entries, table, other, share, last)

    return mutated


def _ahead_other_parity(call):
    """`gathered.Gathers.__call__` mutated where it hands its step's operands on: the parity it reads its
    entries ahead at (`gathered.Held.read`) the other step's."""
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith

    from dew.nn.kernels.templates import gathered

    def mutated(self, ctx, *operands):
        *given, entries, parity = operands
        other = arith.subi(gathered.mgpu_utils.c(1, ir.IntegerType.get_signless(32)),
                           gathered.splat_value(parity))
        return call(self, ctx, *given, entries, _Splat(other))

    return mutated


@pytest.mark.parametrize("mutation", [None, "no-wait", "no-warp-barrier", "one-in-flight", "other-parity",
                                      "other-half-filled", "ahead-other-parity"])
def test_a_load_warp_reading_its_entries_before_their_fills_land_is_caught(mutation):
    """The gathered walk as the kernel builds it, every interleaving holding; and built with its load warps'
    entries mutated in the kernel, each read from its lowered bodies' ops (`_lowered`, `_lowered_reads`):
    their wait for their entries' cp.async groups removed, or leaving one group in flight
    (`cp_async_wait_group(1)`), or the warp not meeting after it (each lane's copy its own till then), a
    step's read may come before the fill it needs lands; their loads reading the other step's half of the
    entries, or their copies filling it, or their gathers handing the read the other step's parity, a read no
    fill of its step wrote. The explorer finds each (row 8657: previously the checker read the wait, the read
    and the fill's half from the body's fields, or read entries from its own `Held`, letting mutated kernels
    pass)."""
    from dew.nn.kernels.templates import gathered

    wait = gathered.mgpu_nvvm.cp_async_wait_group
    mutated = {"no-wait": (gathered.mgpu_nvvm, "cp_async_wait_group", lambda count: None),
               "no-warp-barrier": (gathered.mgpu_utils, "warp_barrier", lambda: None),
               "one-in-flight": (gathered.mgpu_nvvm, "cp_async_wait_group", lambda count: wait(1)),
               "other-parity": (gathered.Held, "entry", _other_parity),
               "other-half-filled": (gathered, "filled", _other_half_filled(gathered.filled)),
               "ahead-other-parity": (gathered.Gathers, "__call__",
                                      _ahead_other_parity(gathered.Gathers.__call__))}
    gathered_walk.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        if mutation is not None:
            patch.setattr(*mutated[mutation])
        threads, arrivals = gathered_walk(1, (3,))
    gathered_walk.cache_clear()
    if mutation is None:
        assert explore(threads, arrivals) > 0
        return
    with pytest.raises(Violation):
        explore(threads, arrivals)


@pytest.mark.parametrize("step", [1, 2], ids=["unwritten", "stale"])
def test_a_load_warp_must_read_its_own_steps_fill(step):
    """Omit a fill of an empty slot or a slot still holding the previous turn's entries."""
    threads, arrivals = gathered_walk(1, (3,))
    mutated = [*threads]
    at = next(index for index, program in enumerate(threads) if any(e.kind == "fill" for e in program))
    program = mutated[at] = threads[at].copy()
    fills = [i for i, event in enumerate(program) if event.kind == "fill"]
    assert program.pop(fills[step]).argument == step
    with pytest.raises(Violation) as found:
        explore(mutated, arrivals)
    assert found.value.kind == "unwritten"



@pytest.mark.parametrize(("stages", "tiles"), [(1, (3,)), (1, (2, 0, 2))], ids=["one-tile", "three-tiles"])
def test_a_tiles_rows_are_read_once_a_tile(stages, tiles):
    """A gathered walk whose rows are the tile's at every step (`rings.Rows.tiled`, a gathered product's):
    each load warp fills its entries at a tile's first step alone and reads them there at every step, no
    step filling the next's, and every interleaving holds."""
    threads, arrivals = gathered_walk(stages, tiles, tiled=True)
    loaders = [program for program in threads if any(event.kind == "copy" for event in program)]
    walked = sum(1 for count in tiles if count)
    for program in loaders:
        assert sum(event.kind == "fill" for event in program) == walked, program
        assert sum(event.kind == "read" for event in program) == sum(tiles), program
    assert explore(threads, arrivals) > 0


def test_a_load_warps_rings_await_their_entries_before_either_gathers():
    """A walk of two gathered rings (`gathered_walk`'s `streams`): each load warp starts both rings' entries
    (`gathered.Started`), then drains its fills once (`gathered.Drained`, its one `fill_wait`) before either
    ring's gathers, so neither ring's wait waits on the other's next-step fill issued after its gathers
    (rather than draining each ring separately), and every interleaving holds."""
    threads, arrivals = gathered_walk(1, (2,), streams=2)
    loaders = [program for program in threads if any(event.kind == "copy" for event in program)]
    for program in loaders:
        # The program's steps, each from its first wait for entries after a step's gathers: every step's waits
        # all before any of its gathers (a check of the first step alone would miss steady-state waits in each
        # ring's gathers), the warp's one drain.
        kinds = [event.kind for event in program if event.kind in ("fill_wait", "copy")]
        steps, gathered = [], True
        for kind in kinds:
            if kind == "fill_wait" and gathered:
                steps.append([])
            gathered = kind == "copy"
            steps[-1].append(kind)
        assert len(steps) == 2, kinds
        for step in steps:
            waits = step.index("copy")
            assert waits == 1 and "fill_wait" not in step[waits:], step
    assert explore(threads, arrivals) > 0


def test_a_gathered_load_warp_skipping_its_slots_release_wait_is_caught():
    """The gathered walk's programs with the second load warp's waits for its slots' release left out (the
    waits `Committed.load` makes first, `rings.Ring.free`), the first warp's arrival still in order: its copy
    of a step lands in a slot whose last step's products may still read it, which the explorer finds."""
    threads, arrivals = gathered_walk(1, (2,))
    loaders = [index for index, program in enumerate(threads)
               if any(event.kind == "copy" for event in program)]
    program = threads[loaders[1]]
    last = max(position for position, event in enumerate(program) if event.kind == "copy")
    mutated = [*threads]
    mutated[loaders[1]] = [event for position, event in enumerate(program)
                           if event.kind != "wait" or position > last]
    assert len(mutated[loaders[1]]) < len(program)
    with pytest.raises(Violation):
        explore(mutated, arrivals)


@pytest.mark.parametrize("late", [False, True], ids=["each ring whole", "a ring's wait dropped"])
def test_rings_on_barriers_apart_take_one_interleaving_in_the_explorer_and_keep_their_violations(late):
    """Eight rings on barriers apart (each a producer's expect and copy onto its own barrier, a consumer's
    wait for it and read of the slot), whose unreduced interleavings are their product: the explorer's
    stubborn sets (`ring_protocol._Touched`) take the rings' moves past each other, its states their sum
    (row 17723: a paired walk's 9.45M states, a stacked one's 38.3M); a consumer reading its slot unwaited
    still caught, its read unordered with the copy landing in it."""
    rings = 8
    threads, arrivals = [], {}
    for ring in range(rings):
        full, slot = (f"full{ring}", 0), ("ring", ring)
        arrivals[f"full{ring}"] = 1
        threads.append([Event("expect", full, 1), Event("copy", slot, full)])
        waited = [] if late and ring == rings - 1 else [Event("wait", full, 0)]
        threads.append([*waited, Event("read", slot)])
    if not late:
        assert explore(threads, arrivals) <= 8 * rings
        return
    with pytest.raises(Violation) as found:
        explore(threads, arrivals)
    assert found.value.kind == "unordered", found.value


def test_one_async_product_keeps_both_sources_until_its_first_covering_commit():
    lhs, rhs, out = ("left", 0), ("right", 1), ("result", 0)
    product = Event("product", out, (lhs, rhs))
    signal = ("done", 0)
    ack = ("ack", 0)
    issue = [product, Event("committed", signal), Event("committed", ack)]
    finish = [Event("wait", ack, 0), Event("write", rhs), Event("read", out), Event("wait", signal, 0)]
    arrivals = {"done": 1, "ack": 1}
    assert explore([issue, finish], arrivals) > 0
    for source in (lhs, rhs):
        with pytest.raises(Violation) as found:
            explore([issue, [Event("write", source), *finish]], arrivals)
        assert found.value.kind == "unordered"


@pytest.mark.parametrize("waits", [True, False], ids=["ordered", "unordered"])
def test_a_slot_under_a_roles_index_is_ordered_against_a_read_of_the_roles_whole(waits):
    """A write of a role's ring's slot (`[0, 1]` of a buffer laid `[role, slot]`) and a read of the role's
    every slot (`[0]`): one location under the other (`_located`'s leading indices, `_overlaps`), so the
    read is ordered after the write by the barrier its thread waits on, and caught where it waits on none.
    The role's other slot (`[0, 0]`) is a location apart from the write's, read unordered with it."""
    writer = [Event("write", ("ring", 0, 1)), Event("arrive", ("filled", 1))]
    apart = [Event("read", ("ring", 0, 0))]
    reader = [Event("wait", ("filled", 1), 0)] if waits else []
    reader.append(Event("read", ("ring", 0)))
    if waits:
        assert explore([writer, apart, reader], {"filled": 1}) > 0
    else:
        with pytest.raises(Violation) as found:
            explore([writer, apart, [*reader, Event("wait", ("filled", 1), 0)]], {"filled": 1})
        assert found.value.kind == "unordered"


@pytest.mark.parametrize(("rows", "refused"),
                         [((2, 3), False), ((0, 8), False), ((8, 9), True), ((0, 16), True)],
                         ids=["a-copied-row", "the-copied-rows", "the-next-row", "the-slot-whole"])
def test_inlined_row_copies_into_a_slots_first_rows_hold_their_reads_alone(rows, refused):
    """A warpgroup's inlined cp.async row copies (`gathered.RowCopies`, an A100 gathered walk's) into a view
    of a 16-row slot's first 8 rows, committed (`gathered.CommitGroup`) and waited for, interpreted
    (`programs`): they write that view alone (its extent), so a read of rows within it is held and one of
    row 8 or of the slot whole refused (`cp_async_violations`)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn.kernels.templates import gathered as gathered_rows

    transforms = swizzling.swizzle_transforms(jnp.bfloat16, 128)

    def body(source_gmem, table_gmem, out_gmem):
        def scoped(ring):
            gathered_rows.RowCopies(128).copied(source_gmem, table_gmem, ring.at[0, 0:8])
            plgpu.inline_mgpu()(gathered_rows.CommitGroup())()
            plgpu.wait_gmem_to_smem(0)
            out_gmem[0] = ring[0, rows[0]:rows[1]][0, 0].astype(jnp.float32)

        swizzling.run_scoped(scoped, plgpu.SMEM((2, 16, 64), jnp.bfloat16, transforms=transforms))

    kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((1,), jnp.float32))
    (events,), _ = programs(kernel, jax.ShapeDtypeStruct((16, 64), jnp.bfloat16),
                            jax.ShapeDtypeStruct((16,), jnp.int32), threads=1)
    assert [event.kind for event in events if event.kind.startswith("cp_")][:2] == ["cp_copy", "cp_commit"]
    assert bool(ring_protocol.cp_async_violations(events)) == refused


def test_an_inline_register_form_adds_no_events_to_its_kernels_program():
    """An inline register form (`inline_forms`: a family's bf16 parts rounded natively, `satfinite_bf16`) is
    each lane's own registers, so the checker reads its kernel (`programs`) as it reads the same kernel
    converting portably: the same events. A form's inlined body is a plain function, which the checker refused
    as a body it read no events of."""
    from dew.nn.kernels.templates import inline_forms

    def program(form):
        def body(out_gmem):
            value = plgpu.layout_cast(jnp.full((64, 64), 3.0, jnp.float32), plgpu.Layout.WGMMA)
            out_gmem[...] = form(value)

        kernel = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((64, 64), jnp.bfloat16))
        return programs(kernel, threads=1)

    assert program(functools.partial(inline_forms.satfinite_bf16, layout=plgpu.Layout.WGMMA)) == program(
        lambda value: value.astype(jnp.bfloat16))
