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
from dew.nn.kernels.templates import mosaic, mosaic_sm90, rings, swizzling

BLOCK = (64, 64)


BOUNDS = {"stages": (1, 2, 3, 4), "consumers": (1, 2, 3), "tiles": ((3,), (2, 0, 3), (1, 4)),
          "in_flight": (0, 1), "unrolled": (False, True)}
"""The checked bounds: a ring's slots, its consumer warpgroups (the family's most, `Wgmma.consumers`), each
persistent tile's steps (an empty tile among them, its walk inactive), a step's products in flight past it,
and a rotation unrolled or a step a trip."""


CASES = [case for case in ring_protocol.configurations(**BOUNDS) if case["in_flight"] < case["stages"]]
"""Every configuration of `BOUNDS` a walk takes: fewer steps in flight than its ring's slots."""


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
        unrolled=BOUNDS["unrolled"])
    if case["in_flight"] < case["stages"]]
"""A rewritten ring's configurations: its producer's lag (its slots less two) none, one and two."""


def _ROWS(consumers: int) -> tuple[int, int]:
    """A consumer's share of a slot's rows, as a cooperative tile's left operand is split."""
    return (BLOCK[0] // consumers, BLOCK[1])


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
           streams: tuple = ("a",), pingpong: bool = False, empty_active: bool = False, joined: bool = False,
           among: bool = False, once: bool = False, fed: bool = False, split: int | None = None,
           products: bool = False, rewritten: bool = False, ahead: bool = False, fenced: bool = True,
           deferred: bool = False, depths: tuple = ()):
    """The ring family's persistent walk at the configuration over a ring of each of `streams`, each step
    reading its slot of each, its two consumers taking alternate tiles whole where `pingpong` (each slot
    released by its tile's owner alone), a tile of no steps active where `empty_active` (its turn taken, its
    walk none), its streams one barrier pair between them where `joined` (`rings.joined`), each step's
    source chosen between two arrays by its tile where `among` (`rings.Among`), each active tile holding a
    block of its own of a once stream where `once` (`Scheduled.once`, one deep, every step reading it), its
    first consumer loading every ring where `fed` (`mosaic_sm90.FED`: no producer), each tile's steps two
    adjacent segments cut at `split` where given (`PersistentWalk`'s segments, their bounds traced), each
    step a warpgroup product of its first two streams' slots into its accumulator where `products` (its
    reads the product's, asynchronous until a wait retires it), each step's slots rewritten by the producer
    behind its loads where `rewritten` (`rings.loads_rewritten`: a read and a write of each, fenced and
    published), each consumer rewriting its rows of its first stream's slots a step ahead where `ahead`
    (`RingFamily.walk`'s `reads_ahead`: its own slot at its range's first step, the next step's as its
    product runs, each write fenced by `plgpu.commit_smem` where `fenced`, its product reading its own
    rows), and where `deferred` a second product, of its first stream's slot and its last stream's slot of
    the step before, issued at the step's start and the last step's drained after the walk
    (`RingFamily._walked`'s `deferred`, FlashAttention 3's PV), each stream `depths` names (pairs of a name
    and its slots) in a ring of its own depth (`Family.streams`' `depths`): each warpgroup's program and the
    barriers' arrivals (`ring_protocol.programs`)."""
    family = REWRITING if rewritten else mosaic_sm90.FED if fed else mosaic_sm90.WGMMA
    starts = [sum(tiles[:index]) for index in range(len(tiles))]
    names = streams  # the streams' names, not their allocations' keys (a joined pair's one)

    def body(x_gmem, out_gmem):
        def scope(*, streams):
            walked_streams, held_streams = (streams["walked"], streams["once"]) if once else (streams, None)

            def schedule(index):
                tile = index[0]
                steps = tile_value(tile, tiles)
                view = (x_gmem, lambda step: (tile_value(tile, starts) + step, 0))
                source = rings.Among(lambda step: tile % 2, (view, view)) if among else view
                views = dict.fromkeys(names, source)
                held = {"o": (x_gmem, lambda step: (tile, 0))} if once else {}
                return (steps > 0) | empty_active, steps, views, tile, held

            def issue(wg, tile, walk, *, active):
                held = walk.once()

                def step(index, slots, carry, accumulators):
                    for name in names:
                        slots[name][0, 0]
                    for slot in held.values():
                        slot[0, 0]
                    return carry, accumulators

                stepped = _multiplying(family, *names[:2], interpret=False) if products else step
                shapes = (BLOCK,) if products else ()
                if ahead:
                    stepped = _rewriting(family, names, wg, consumers, fenced=fenced)
                    shapes = (_ROWS(consumers),)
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
                if split is None:
                    walk(stepped, None, shapes)
                    return
                steps = tile_value(tile, tiles)
                cut = jnp.minimum(split, steps)
                walk(((stepped, 0, cut), (stepped, cut, steps)), None, shapes)

            def finish(*_, **__):
                pass

            def prepared(tile, index, slots):
                del tile, index
                for name in names:
                    slots[name][0, 0] = slots[name][0, 0] + 1

            family.persist(walked_streams, (len(tiles),), schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=(), interpret=False, in_flight=in_flight,
                           unrolled=unrolled, pingpong=pingpong, once=held_streams,
                           **({"prepared": prepared, "producer": REWRITING.rewrite_producer}
                              if rewritten else {}))

        ringed = family.streams(dict.fromkeys(streams, (BLOCK, jnp.bfloat16)), stages,
                                1 if pingpong else consumers, joined=streams if joined else (),
                                depths=dict(depths))
        family.scoped(scope, streams={"walked": ringed,
                                      "once": family.streams({"o": (BLOCK, jnp.bfloat16)}, 1, consumers)}
                      if once else ringed)

    kernel = family.kernel(body, out_type=jax.ShapeDtypeStruct((8, 8), jnp.float32), grid=(1,),
                           grid_names=("programs",), consumers=consumers, interpret=False, name="ring_model")
    rows = max(sum(tiles), 1) * BLOCK[0]
    return programs(kernel, jnp.zeros((rows, BLOCK[1]), jnp.bfloat16), threads=consumers + (not fed))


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
    threads, arrivals = walked(**case, streams=STREAMS, rewritten=True, products=products)
    producer = threads[-1]
    steps = sum(case["tiles"])
    assert sum(event.kind == "load" for event in producer) == len(STREAMS) * steps
    assert sum(event.kind == "write" for event in producer) == len(STREAMS) * steps
    assert explore(threads, arrivals) > 0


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


DEEPER = [{**case, "depths": (("b", shallow),)} for case in ring_protocol.configurations(
    stages=(2, 3, 4), consumers=(1, 2), tiles=((3,), (2, 0, 3)), in_flight=(0, 1), unrolled=(False, True))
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
    threads, arrivals = walked(**case, streams=STREAMS, products=products)
    producer = threads[-1]
    assert sum(event.kind == "load" for event in producer) == len(STREAMS) * sum(case["tiles"])
    assert explore(threads, arrivals) > 0


HELD_TWO = list(ring_protocol.configurations(
    stages=(4,), consumers=(1, 2), tiles=((3,), (2, 0, 3)), in_flight=(0,), unrolled=(False, True)))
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
    threads, arrivals = walked(**case, streams=STREAMS, depths=(("b", 2),), **{form: True})
    assert explore(threads, arrivals) > 0


def test_a_walk_deferring_a_one_deep_stream_is_refused():
    """A deferred stream's ring one deep beside a deeper one: the step's slot of it held for the next step's
    product is the one its producer refills for that step, so the walk is refused as it traces
    (`RingFamily.walk`) rather than waiting forever."""
    with pytest.raises(ValueError):
        walked(2, 1, (3,), 0, unrolled=False, streams=STREAMS, depths=(("b", 1),), deferred=True)


def test_a_rewrite_published_before_its_write_is_caught():
    """The producer's first publish of a rewritten step moved before the step's writes: a consumer may read
    the slot before the rewrite lands, which the checker gives."""
    threads, arrivals = walked(3, 1, (3,), 0, unrolled=False, streams=STREAMS, rewritten=True)
    producer = threads[-1]
    write = _first(producer, "write")
    publish = _first(producer, "arrive", after=write)
    reordered = list(producer)
    published = reordered.pop(publish)
    reordered.insert(write, published)
    with pytest.raises(Violation) as found:
        explore([*threads[:-1], reordered], arrivals)
    assert found.value.kind == "unordered"


REWRITTEN_AHEAD = list(ring_protocol.configurations(
    stages=(2, 3, 4), consumers=(1, 2), tiles=((3,), (2, 0, 3)), in_flight=(0,), unrolled=(False, True)))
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
    threads, arrivals = walked(**case, streams=STREAMS, ahead=True)
    assert explore(threads, arrivals) > 0


def test_a_rewrite_ahead_its_product_reads_unfenced_is_caught():
    """The same walk with no fence between a consumer's rewrite and the product that reads it
    (`plgpu.commit_smem` left out): the product may read the rows as they were, which the checker gives."""
    threads, arrivals = walked(3, 1, (3,), 0, unrolled=False, streams=STREAMS, ahead=True, fenced=False)
    with pytest.raises(Violation) as found:
        explore(threads, arrivals)
    assert found.value.kind == "unfenced"


LOGITS = mosaic.Product("a", "s", left="o", ahead=True)
"""A walk's product issued a step ahead of its read (`Issuer.scored`): the logits of stream `a`'s slots
against the tile's once block `o`, as an attention forward's `Q Kᵀ`."""


AHEAD_CASES = [case for case in ring_protocol.configurations(
    stages=(2, 3), consumers=(1, 2), tiles=((3,), (2, 0, 3)), in_flight=(0, 1), unrolled=(False,))
    if case["in_flight"] < case["stages"]]
"""An ahead walk's configurations: two slots at least (`mosaic.ahead_stages`), its weighted product in flight
past its step or not."""


@functools.cache
def ahead_walked(stages: int, consumers: int, tiles: tuple, in_flight: int, unrolled: bool):
    """The ring family's persistent walk over streams `a` and `b` and a once block `o`, each step reading its
    logits (`LOGITS`: issued by the step before it into the walk's one accumulator, `ahead_scoped`, the
    next step's issued after the read where more follow) and then issuing `o @ b` into its accumulator,
    which runs past the step where `in_flight` (FlashAttention 3's PV under the next logits): each
    warpgroup's program and the barriers' arrivals (`ring_protocol.programs`)."""
    family = mosaic_sm90.WGMMA
    starts = [sum(tiles[:index]) for index in range(len(tiles))]

    def body(x_gmem, out_gmem):
        def scope(*, streams):
            def schedule(index):
                tile = index[0]
                view = (x_gmem, lambda step: (tile_value(tile, starts) + step, 0))
                held = {"o": (x_gmem, lambda step: (tile, 0))}
                steps = tile_value(tile, tiles)
                return steps > 0, steps, dict.fromkeys("ab", view), tile, held

            def issue(wg, tile, walk, *, active):
                held = walk.once()

                def step(index, slots, carry, accumulators):
                    (acc,) = accumulators
                    family.scored(LOGITS, held["o"], index, slots, BLOCK, pending=in_flight)
                    return carry, (family.products(acc, held["o"], slots["b"]),)

                family.ahead_scoped(BLOCK, lambda: walk(step, None, (BLOCK,), products=(LOGITS,)))

            family.persist(streams["walked"], (len(tiles),), schedule, issue, lambda *_, **__: None,
                           consumers=consumers, axis="programs", outputs=(), interpret=False,
                           in_flight=in_flight, unrolled=unrolled, once=streams["once"])

        family.scoped(scope, streams={
            "walked": family.streams(dict.fromkeys("ab", (BLOCK, jnp.bfloat16)), stages, consumers),
            "once": family.streams({"o": (BLOCK, jnp.bfloat16)}, 1, consumers)})

    kernel = family.kernel(body, out_type=jax.ShapeDtypeStruct((8, 8), jnp.float32), grid=(1,),
                           grid_names=("programs",), consumers=consumers, interpret=False, name="ring_model")
    rows = max(sum(tiles), 1) * BLOCK[0]
    return programs(kernel, jnp.zeros((rows, BLOCK[1]), jnp.bfloat16), threads=consumers + 1)


@pytest.mark.parametrize("case", AHEAD_CASES, ids=[
    f"stages{c['stages']}-consumers{c['consumers']}-tiles{c['tiles']}-inflight{c['in_flight']}"
    for c in AHEAD_CASES])
def test_a_walk_issuing_its_logits_ahead_holds_every_property_in_every_interleaving(case):
    """A walk whose logits each step reads were issued by the step before it (`Issuer.scored`), its weighted
    product kept in flight past its step or not: every interleaving explored, each property held, its
    logits' stream read a step early, its slot given back by the step that reads its product (`Slots.held`),
    the other a step later (`rings.released`), the last step's settle counting the products every run
    issues (`sure_commits`)."""
    threads, arrivals = ahead_walked(**case)
    # Each step's two slots and each active tile's once block.
    loads = 2 * sum(case["tiles"]) + sum(steps > 0 for steps in case["tiles"])
    assert sum(event.kind == "load" for event in threads[-1]) == loads
    assert explore(threads, arrivals) > 0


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
    threads, arrivals = walked(**case, deferred=True)
    assert sum(event.kind == "load" for event in threads[-1]) == 3 * sum(case["tiles"])
    assert explore(threads, arrivals) > 0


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

    kernel = family.kernel(body, out_type=jax.ShapeDtypeStruct((8, 8), jnp.float32), grid=(1,),
                           grid_names=("programs",), consumers=1, interpret=False,
                           name="gated_deferred_model")
    return programs(kernel, jnp.zeros((GATED_STEPS * BLOCK[0], BLOCK[1]), jnp.bfloat16), threads=2)


@pytest.mark.parametrize("stages", [2, 3])
def test_a_deferred_step_reads_the_step_befores_slot_waiting_for_no_load_of_its_own(stages):
    """A walk deferring its products of a stream a step reads the step before's slot before its own load
    lands, awaiting that load past the step's products (`rings.Slots.done`), the last step's slot read by
    the drain: with its producer loading each step only once the consumer has read the step before's, every
    interleaving explored ends, each property held, where a step awaiting its own load first deadlocks."""
    threads, arrivals = gated_deferred(stages)
    assert sum(event.kind == "load" for event in threads[-1]) == GATED_STEPS
    assert explore(threads, arrivals) > 0


@functools.cache
def segmented(stages: int, consumers: int, segments: tuple, in_flight: int, unrolled: bool):
    """One ring walk's adjacent segments with traced bounds and a nonzero origin."""
    family = mosaic_sm90.WGMMA
    starts = [sum(segments[:index]) for index in range(len(segments))]
    total = sum(segments)

    def body(x_gmem, out_gmem):
        first = jax.lax.axis_index("programs") + 3

        def scope(*, streams):
            rings = family.opened(streams)
            views = {"a": (x_gmem, lambda step: (step - first, 0))}

            def step(index, slots, carry, accumulators):
                slots["a"][0, 0]
                return carry, accumulators

            def consumer(wg):
                family.walk(rings, tuple((step, first + lo, first + lo + count)
                                         for lo, count in zip(starts, segments, strict=True)),
                            None, (), interpret=False, first=first, in_flight=in_flight, unrolled=unrolled)

            family.scheduled(consumers, consumer, lambda: family.stream(rings, views, first, first + total))

        family.scoped(scope, streams=family.streams({"a": (BLOCK, jnp.bfloat16)}, stages, consumers))

    kernel = family.kernel(body, out_type=jax.ShapeDtypeStruct((8, 8), jnp.float32), grid=(1,),
                           grid_names=("programs",), consumers=consumers, interpret=False,
                           name="segmented_ring_model")
    return programs(kernel, jnp.zeros((total * BLOCK[0], BLOCK[1]), jnp.bfloat16), threads=consumers + 1)


def _owned(tiles: tuple, empty_active: bool = False) -> list[int]:
    """Each consumer's steps under ping-pong: the active tiles' in turn, the first consumer's first."""
    steps = [0, 0]
    for turn, count in enumerate(count for count in tiles if count or empty_active):
        steps[turn % 2] += count
    return steps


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
def gathered_walk(stages: int, tiles: tuple, streams: int = 1, tiled: bool = False):
    """The tcgen05 family's persistent walk over `streams` gathered streams and a plain one the first load
    warp copies whole (`gathered_walks.gathered_kernel`, unstored), its tiles' rows `tiles`: each program,
    the epilogue warpgroup's and each of the issuing warpgroup's warps' (`ring_protocol.programs`), and the
    barriers' arrivals; its rows the tile's at every step where `tiled` (`rings.Rows.tiled`, a gathered
    product's)."""
    starts = [sum(tiles[:index]) for index in range(len(tiles))]
    height, width = GATHERED
    names = tuple(f"x{index}" for index in range(streams))

    def views(operands, tile):
        x_gmem, table_gmem, w_gmem, _ = operands

        def rows(step):
            return rings.Rows(table_gmem, tile * height, (step,), 1, tiled=tiled)

        start = tile_value(tile, starts)
        return {**dict.fromkeys(names, (x_gmem, rows)), "w": (w_gmem, lambda step: (start + step, 0))}

    blocks = {**dict.fromkeys(names, (GATHERED, jnp.bfloat16)), "w": (PLAIN, jnp.bfloat16)}
    kernel = gathered_kernel(blocks, names, tiles, views, ACCUMULATOR, stages=stages, stored=False,
                             out=jax.ShapeDtypeStruct((8, 8), jnp.float32), name="gathered_model")
    operands = (jnp.zeros((len(tiles) * height, width * max(tiles)), jnp.bfloat16),
                jnp.zeros((len(tiles) * height,), jnp.int32),
                jnp.zeros((max(sum(tiles), 1) * PLAIN[0], PLAIN[1]), jnp.bfloat16))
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


def _first_release(threads) -> tuple[int, int, int]:
    """The product warp of a gathered walk's programs (`gathered_walk`), and the places in its program of its
    first product and of the first commit after it, which releases the product's slots."""
    [at] = [index for index, program in enumerate(threads)
            if any(event.kind == "product" for event in program)]
    program = threads[at]
    product = next(position for position, event in enumerate(program) if event.kind == "product")
    release = next(position for position, event in enumerate(program)
                   if position > product and event.kind == "committed")
    return at, product, release


def test_a_tcgen05_release_committed_before_its_product_is_caught():
    """The gathered walk's programs with the product warp's first commit releasing a slot moved before the
    product that reads it (a release before its product, `CommittedRing.release` ahead of `products`): the
    load warps refill the slot while the product may still read it, which the explorer finds."""
    threads, arrivals = gathered_walk(1, (2,))
    at, product, release = _first_release(threads)
    program, mutated = threads[at], [*threads]
    mutated[at] = [*program[:product], *program[product + 1:release + 1], program[product],
                   *program[release + 1:]]
    with pytest.raises(Violation):
        explore(mutated, arrivals)


def test_a_slot_written_after_its_products_commit_issues_but_before_it_completes_is_caught():
    """The gathered walk's programs with the product warp writing its first product's left slot right after
    the commit that releases it: a commit completes asynchronously (`tcgen05.commit`), so its issue orders
    nothing of its thread's after it, and the write may land while the product still reads the slot, which
    the explorer finds; a thread orders itself after the product only by a wait observing the commit's
    arrival."""
    threads, arrivals = gathered_walk(1, (2,))
    at, product, release = _first_release(threads)
    program, mutated = threads[at], [*threads]
    mutated[at] = [*program[:release + 1], Event("write", program[product].argument[0]),
                   *program[release + 1:]]
    with pytest.raises(Violation):
        explore(mutated, arrivals)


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
        step = ["copy"] * tiles
        assert kinds == ["fill", "fill_wait", "read", *step, "fill",
                         "fill_wait", "read", *step, "fill",
                         "fill_wait", "read", *step], kinds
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

    def mutated(entries, table, parity, share):
        other = arith.subi(gathered.mgpu_utils.c(1, ir.IntegerType.get_signless(32)), parity)
        return filled(entries, table, other, share)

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
    (`cp_async_wait_group(1)`), or the warp not meeting after it (each lane's copy its own till then, base
    review 760be77fe F4), a step's read may come before the fill it needs lands; their loads reading
    the other step's half of the entries, or their copies filling it, or their gathers handing the read the
    other step's parity, a read no fill of its step wrote. The explorer finds each (row 8657; base reviews
    0991196fb F2 and 9d013a4b9 F1: the checker read the wait, the read and the fill's half from the body's
    fields, so each mutated kernel passed; head review of 0099a4701 F2: it read the entries from a Held of
    its own, so a gather handing on another parity passed)."""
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


def test_a_load_warp_reading_entries_no_fill_wrote_is_caught():
    """The gathered walk's programs with a load warp's fill of its next step's entries left out (the fill
    `gathered.Held.copied_ahead` issues after a step's gathers): the next step reads the other parity's
    entries, which no fill wrote, and the explorer refuses it ("unwritten"), where a read was ordered only
    against writes and passed a parity never filled (base review ae8a242ed F3)."""
    threads, arrivals = gathered_walk(1, (3,))
    [at, *_] = [index for index, program in enumerate(threads)
                if any(event.kind == "fill" for event in program)]
    fills = [position for position, event in enumerate(threads[at]) if event.kind == "fill"]
    mutated = [*threads]
    mutated[at] = [event for position, event in enumerate(threads[at]) if position != fills[1]]
    with pytest.raises(Violation) as found:
        explore(mutated, arrivals)
    assert found.value.kind == "unwritten"


@pytest.mark.parametrize(("stages", "tiles"), [(1, (3,)), (1, (2, 0, 2))], ids=["one-tile", "three-tiles"])
def test_a_tiles_rows_are_read_once_a_tile(stages, tiles):
    """A gathered walk whose rows are the tile's at every step (`rings.Rows.tiled`, a gathered product's):
    each load warp fills its entries at a tile's first step alone and reads them there at every step, no
    step filling the next's (base review ae8a242ed F6), and every interleaving holds."""
    threads, arrivals = gathered_walk(stages, tiles, tiled=True)
    loaders = [program for program in threads if any(event.kind == "copy" for event in program)]
    walked = sum(1 for count in tiles if count)
    for program in loaders:
        assert sum(event.kind == "fill" for event in program) == walked, program
        assert sum(event.kind == "read" for event in program) == sum(tiles), program
    assert explore(threads, arrivals) > 0


def test_a_load_warp_reading_a_stale_steps_entries_is_caught():
    """The gathered walk's programs with a load warp's fill of its third step's entries left out (the fill
    its second step issues, `gathered.Filled`): the third step reads the parity its first step's entries
    still hold, which a fill wrote and its wait ordered, and the explorer refuses it ("unwritten": no fill of
    that step's), where an untagged read passed a stale step's entries (base review 571a5ee10 F2)."""
    threads, arrivals = gathered_walk(1, (3,))
    [at, *_] = [index for index, program in enumerate(threads)
                if any(event.kind == "fill" for event in program)]
    mutated = [*threads]
    mutated[at] = [event for event in threads[at] if not (event.kind == "fill" and event.argument == 2)]
    assert len(mutated[at]) == len(threads[at]) - 1
    with pytest.raises(Violation) as found:
        explore(mutated, arrivals)
    assert found.value.kind == "unwritten"


def test_a_load_warps_rings_await_their_entries_before_either_gathers():
    """A walk of two gathered rings (`gathered_walk`'s `streams`): each load warp starts both rings' entries
    (`gathered.Started`), then drains its fills once (`gathered.Drained`, its one `fill_wait`) before either
    ring's gathers, so neither ring's wait waits on the other's next-step fill issued after its gathers (base
    reviews 103007773 F4, b68fc2382 F6: each ring's own drain), and every interleaving holds."""
    threads, arrivals = gathered_walk(1, (2,), streams=2)
    loaders = [program for program in threads if any(event.kind == "copy" for event in program)]
    for program in loaders:
        # The program's steps, each from its first wait for entries after a step's gathers: every step's waits
        # all before any of its gathers (base review a1ad2b4ca F6: a check of the first step alone passed
        # steady-state waits in each ring's gathers), the warp's one drain.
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


GATHERS = {
    "a row apart": ((2, 2), (([1],),), ("ring", 0), False),
    "its row": ((2, 2), (([1],),), ("ring", 1), True),
    "a cell apart": ((2, 2), ((0, [1]),), ("ring", 0, 0), False),
    "its cell": ((2, 2), ((0, [1]),), ("ring", 0, 1), True),
    "a picked cell apart": ((2, 2), (([1],), (0, 0)), ("ring", 1, 1), False),
    "its picked cell": ((2, 2), (([1],), (0, 0)), ("ring", 1, 0), True),
    "a rank-two pick apart": ((4,), (([[0, 1], [2, 3]],), (1, 0)), ("ring", 1), False),
    "its rank-two pick": ((4,), (([[0, 1], [2, 3]],), (1, 0)), ("ring", 2), True),
    "an empty gather": ((2, 2), (([],),), ("ring", 0), False),
    "an empty pick": ((2, 2), (([1],), ([],)), ("ring", 1), False),
}
"""Each gather cell's ref shape, its indexers in turn (a list an array of indices), the location the other
warpgroup writes, and whether that write shares memory with the gather's read."""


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
    (events,), _ = programs(kernel, jnp.zeros((16, 64), jnp.bfloat16), jnp.zeros((16,), jnp.int32), threads=1)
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
