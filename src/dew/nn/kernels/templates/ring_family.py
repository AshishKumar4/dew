"""The templates' TMA ring family (design §6): `RingFamily`, a family whose loads a producer warpgroup issues
by TMA into `Ring`s beside consumer warpgroups at `setmaxnreg` budgets, sm90's and sm100's, on `mosaic`'s
toolkit (its `Family`, walk, loads and stores)."""

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
from jax import lax, numpy as jnp
from jax._src.lib.mlir.dialects import nvvm
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation
from dew.nn.kernels.templates import after_walk, bodies, handoffs, persistent, resources, stores, swizzling
from dew.nn.kernels.templates.cost import Stated
from dew.nn.kernels.templates.mosaic import (
    Family,
    Product,
    Turns,
    ahead_streams,
    commits,
    kernel,
    stepped,
    sure_commits,
)
from dew.nn.kernels.templates.rings import (
    JOINED,
    JoinedRing,
    Loop,
    Ring,
    Slots,
    Turn,
    drain,
    loads,
    loads_rewritten,
    opened_joined,
    passed,
    publish_barriers as rings_published,
    released,
    released_once,
    rotation as rings_rotation,
    stepping,
    streamed,
)
from dew.nn.kernels.templates.stores import (
    EXCHANGED_COLUMNS,
    Output,
    PartialBuffers,
    Scattered,
    Stores,
    chunked,
    column_chunks,
    exchange_barriers,
    exchanged_staging,
    output_staging,
    staged_chunks,
    stored,
)

if TYPE_CHECKING:
    from dew.nn.kernels.templates.fed import Feed


def _fenced(ctx) -> None:
    """An inline body (`plgpu.inline_mgpu`) ordering the thread's global writes the async proxy made (TMA's)
    before its generic loads (PTX's `fence.proxy.async.global`); it returns nothing, an inline body's
    results its returned values alone. A fence alone: no work a count prices."""
    del ctx
    nvvm.fence_proxy(nvvm.ProxyKind.async_global)


def _staged_swizzle(shape: tuple, dtype, consumers: int) -> int | None:
    """A block's swizzle where its rows are wider than the widest swizzle but no whole number of them (160
    bf16 columns: 320 bytes), the widest its columns take, and each of its `consumers`' even share of them,
    where it divides them (`swizzling.swizzle_for`: 32 bytes for 160 among two; a 96-column block two walkers
    slice 48 each at 32 bytes, where 64 bytes' 32-column tiles took no 48-column slice); inference's own
    (None) for every block it staged before, a row of whole widest swizzles or one narrower than one. Chosen
    only where the launch states no block's swizzle (`streams`' `swizzles`): a product's partner a launch
    stages at its own swizzle may need this one's (row 14431)."""
    widest = swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES)
    columns = shape[-1]
    if columns <= widest or columns % widest == 0:
        return None
    shares = (columns // consumers,) if consumers > 1 and columns % consumers == 0 else ()
    return swizzling.swizzle_for(dtype, columns, *shares)


def _published(ring: Ring, masked) -> Ring:
    """`ring` as its consumers read it where a rewriting role publishes its slots (`RingFamily.persist`'s
    `prepared`): each slot awaited at `masked`, the rewrite's publish barrier, in its loads' place, and
    released as a slot is (`Ring.release`); a ring whose loads arrive at barriers of its own kind refused."""
    if not (dataclasses.is_dataclass(ring) and "full" in {field.name for field in dataclasses.fields(ring)}):
        raise NotImplementedError(f"a {type(ring).__name__}'s slots are published by no rewriting role")
    return dataclasses.replace(ring, full=masked)


class RingFamily[Accumulator](Family[dict, dict[str, Ring], Accumulator]):
    """A family whose loads a producer warpgroup issues by TMA into `Ring`s, beside one or two consumer
    warpgroups at `setmaxnreg` budgets (`roles`): sm90's and sm100's. Its walk acquires each step's slots as
    the step reads them and releases them once its products are done (`Slots`). Its products read their
    operands from the rings, a block's rows staged at the widest swizzle, 128 bytes. Composed with an issuer
    (`Issuer`) its walks read the home of (`accumulated`, `settled`)."""

    bulk_exchange: bool = False
    """Whether a balanced tail's fp32 partials move through shared memory by TMA (`fixed_up`'s exchange):
    its accumulator's layout written to and read back from a swizzled chunk (WGMMA's); mma.sync's layouts
    infer none for it (an sm120 tile's lowering refused it), tensor memory's leave by its threads' stores.
    A persistent launch exchanging so (`persist`'s and `persist_scratch`'s `exchanged`) scopes the exchange's
    barriers, its chunks in its first output's staging bytes."""

    def persist_scratch(self, consumers: int, rewrites: tuple[int, ...] = (), *,
                        pingpong: bool = False, exchanged: bool = False) -> tuple[tuple, int]:
        scratch, addresses = super().persist_scratch(consumers, rewrites, pingpong=pingpong)
        moving = exchanged and self.bulk_exchange
        # Each rewritten ring's slots' publish barriers (`persist`'s `prepared`).
        return ((*scratch, *(exchange_barriers(consumers),) * moving, *rings_published(rewrites)),
                addresses)
    bounded_loads = True
    pads_loaded = True
    fixes_up = True
    gathers_rows = True
    reads_settled = True
    selects_sources = True
    takes_pingpong = True
    walks_once = True
    stores_narrowed = True
    stores_chunks = True
    # Mosaic GPU's default for a warpgroup (its CompilerParams' 128 x 4 x 4 bytes).
    warpgroup_reduction_scratch = 2048
    stores_through_registers = False
    copy_extent = 256

    def registers(self, consumers: int, programs: int = 1, producer: int | None = None,
                  joined: tuple = ()) -> int:
        return resources.consumer_registers(consumers, programs, producer, self.joined_shares(joined))

    def column_unit(self, dtype) -> int:
        return swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES)

    def staged_column_unit(self, dtype) -> int:
        # A block whose rows are no whole widest swizzles staged at a narrower one (`streams`): 32 bf16
        # columns at 64 bytes, so a 160-column block (nvjet's n=2560 forward's 128 x 160) stages.
        return swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES // 2)

    def depths(self, dtype) -> tuple[int, ...]:
        return (swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES),)

    def walked_depth(self, dtype) -> int:
        # A wgmma's depth, 32 bytes: its descriptor reads rows of an operand whose columns are contiguous in
        # 8-row swizzle atoms, so a product of such an operand and one in registers steps by it.
        return 32 // jnp.dtype(dtype).itemsize

    def kernel(self, entry, *, out_type, grid: tuple, grid_names: tuple, consumers: int,
               interpret: bool, approx_math: bool = True, name: str | None = None,
               cluster: int = 1, cost: pl.CostEstimate | Stated | None = None,
               model_flops: int | None = None,
               reducing_warpgroups: int = 0, resident: int = 1, scalars: int = 0,
               prefetched: Callable | None = None, registers: resources.StatedRegisters = None,
               reduces: bool = True, producer: int | None = None, shared: int | None = None, tmem: int = 0,
               moves: bool | None = None, joined: tuple = (), roles: bool = False) -> Callable:
        # Its programs read a table from global memory as any operand.
        del scalars
        if cluster > self.cluster:
            raise ValueError(f"{self.name} launches a cluster of at most {self.cluster}, not {cluster}")
        compiled = self.compiled_with(approx_math=approx_math)
        assert isinstance(compiled, plgpu.CompilerParams), "a ring family's kernels are Mosaic GPU's"
        return kernel(entry, out_type=out_type, grid=grid, grid_names=grid_names,
                      warpgroups=self.warpgroups(consumers, joined), family=self.name, interpret=interpret,
                      name=name, cluster=cluster, cost=cost, model_flops=model_flops, prefetched=prefetched,
                      roles=roles, model=(None if registers is None
                             else resources.register_model(self, consumers, registers, producer=producer,
                                                           programs=resident, shared=shared, tmem=tmem,
                                                           moves=moves, joined=joined,
                                                           target=generation.gpu_target())),
                      # scratch, `reduction_scratch`), and each implicitly reducing warpgroup's share.
                      compiled=dataclasses.replace(
                          compiled, min_blocks_per_sm=resident,
                          reduction_scratch_bytes=((self.reduction_scratch if reduces else 0)
                                                   + self.warpgroup_reduction_scratch * reducing_warpgroups)))

    def program_scoped(self, body, *allocations, streams):
        return swizzling.run_scoped(lambda *refs, **rings: body(*refs, streams=rings), *allocations,
                                    **streams, collective_axes="wg")

    def roles(self, consumers: int, producer: int | None = None) -> handoffs.Schedule:
        return handoffs.Schedule((handoffs.Role("consumer", consumers), handoffs.Role("producer", weight=0)),
                                 floor=producer)

    def streams(self, blocks: dict, stages: int, consumers: int, multicast: tuple[str, ...] = (),
                swizzles: dict[str, int] | None = None, copies: dict[str, int] | None = None,
                gathered: tuple[str, ...] = (), joined: tuple[str, ...] = (),
                depths: dict[str, int] | None = None) -> dict:
        from dew.nn.kernels.templates import gathered as gathered_rows  # it builds on `Ring`
        from dew.nn.kernels.templates.rings import joined as joined_rings, ring

        # Each stream's ring `stages` deep, or as deep as `depths` names it: a walk turns each at its own
        # depth (`rings.Turn.within`), and its producer loads each at its own turn (`rings.streamed`).
        depth = {name: (depths or {}).get(name, stages) for name in blocks}
        allocated = {name: gathered_rows.ring(shape, dtype, depth[name], consumers=consumers)
                     if name in gathered else
                     ring(shape, dtype, depth[name], consumers=consumers, multicast=name in multicast,
                          swizzle=(swizzles or {}).get(name, None if swizzles else
                                                       _staged_swizzle(shape, dtype, consumers)),
                          copies=(copies or {}).get(name, 1))
                     for name, (shape, dtype) in blocks.items()}
        # The streams `joined` names, one barrier pair between them (`rings.joined`), in the place of its
        # first: each step's loads of them awaited once and their slots given back once.
        together = tuple(name for name in joined if name in allocated and name not in gathered)
        if len(together) < 2:
            return allocated
        key, pair = joined_rings({name: allocated[name] for name in together}, multicast)
        return {key if name == together[0] else name: pair if name == together[0] else value
                for name, value in allocated.items() if name not in together[1:]}

    def opened(self, allocated: dict, views: dict | None = None) -> dict[str, Ring]:
        from dew.nn.kernels.templates import gathered  # it builds on `Ring`

        del views
        # A gathered stream's load barriers are shared memory of its own (`gathered.ring`), initialized here:
        # a program opens its rings once, every warpgroup before the roles split (`Ring.initialized`; its
        # gathered rings' users, a forward's `_launched` and `persist`, open them so).
        rings = {}
        for name, scoped in allocated.items():
            if JOINED in name:
                rings.update(opened_joined(name, scoped))
            else:
                plain = isinstance(scoped['full'].dtype, plgpu_core.BarrierType)
                rings[name] = (Ring if plain else gathered.Ring)(**scoped)
        for ring_ in rings.values():
            ring_.initialized()
        return rings

    def held_once(self, allocated: dict, views: dict, once: dict, once_views: Mapping
                  ) -> tuple[dict[str, Ring], dict, dict[str, Ring]]:
        # Its once streams held apart, one deep, beside its rings.
        return self.opened(allocated, views), views, self.opened(once, dict(once_views))

    def stream(self, streams, views: dict, lo, hi, *, again: "after_walk.Decided | None" = None) -> None:
        rings = tuple(streams.values())

        def tiles(index):
            return tuple(ring.viewed(views[name], index) for name, ring in zip(streams, rings, strict=True))

        streamed(rings, tiles, lo, hi)
        if again is not None:
            pl.when(again.taken())(lambda: streamed(rings, tiles, lo, hi, counted=hi - lo))

    def output_staging(self, outputs: tuple, consumers: int, chunks: tuple[int, int] | None = None, *,
                       whole: bool = False) -> list:
        # Each consumer's share of each output in its chunk buffers, not the whole tile (`output_staging`):
        # a packed one's its chunk's stored columns (`stores.Output`), a transposed one's `[columns, rows]`;
        # no window read back, so whole stores or not alike.
        del whole
        buffers = []
        for output in map(Output.of, outputs):
            (rows, columns) = output.shape
            packed = (output,) if output.divisor > 1 or output.transposed else ()
            chunk, count = output_staging(columns, (output.dtype,), chunks, piece=self.chunk_columns(columns),
                                          packed=packed)
            stored = chunk // output.divisor
            block = (stored, rows) if output.transposed else (rows, stored)
            buffers.append(plgpu.SMEM((consumers, count, *block), output.dtype))
        return buffers

    def persist(self, streams, tiles: tuple[int, ...], schedule: Callable, issue: Callable, finish: Callable,
                *, consumers: int, axis: str, outputs: tuple, interpret: bool, in_flight: int = 0,
                unrolled: bool = False, accumulators: tuple = (), producer: int | None = None,
                pingpong: bool = False, chunks: tuple[int, int] | None = None,
                once: dict | None = None, whole: bool = False, exchanged: bool = False,
                prepared: Callable | None = None, settled: frozenset = frozenset()) -> None:
        """`mosaic.Family.persist`. With `prepared` (`rewrite_producer`), `prepared(tile, index, slots)`
        rewrites each step's slots in shared memory before the consumers' products read them, run by the
        producer warpgroup behind its loads (`rings.loads_rewritten`), at `producer` registers no fewer
        than the family's `rewrite_producer`: each step's publish barrier, arrived at once its slots are
        rewritten, is what the consumers wait for in the loads' place, releasing the slots as they would;
        their products read the stage as a plain product's (warpgroup MMA's SS form, where a transform in
        their registers takes its RS form, which measured slower than its plain product on an H100). With
        `settled` streams (`bodies.settled`'s operands; its launch's roles waiting for themselves,
        `kernel`'s `roles`), the producer issues their first steps before its wait (`rings.loads`), each a
        program's own plain ring or joined pair's member (`rings.joined`: its slot's load barrier takes one
        arrival a member, so a settled member copied ahead and its partner after fill it once both land);
        a gathered stream's addresses and a multicast slot are another's to ready."""
        del accumulators, whole  # its consumers' walks carry their own; its stores read no window back
        self.pingponged(pingpong)
        if once is not None and pingpong:
            # A tile's once slot is released by each consumer that walks it, its owner's alone under
            # ping-pong, whose partner passes its tiles by no once ring of its own.
            raise NotImplementedError(f"{self.name}'s ping-pong tiles hold no once streams")
        if prepared is not None and (self.rewrite_producer is None or pingpong or once is not None
                                     or (producer or 0) < self.rewrite_producer):
            raise NotImplementedError(f"{self.name}'s producer rewrites no step's slots under ping-pong or "
                                      f"once streams, nor below {self.rewrite_producer} registers")
        # The producer loads every tile's steps into the rings at a counter running across the tiles, so
        # a tile's first loads go out while the consumers store the last one (`_tiled`); a tile's once
        # streams into their one-deep rings at its turn, before its steps (`rings.loads`).
        self.settling(settled)
        rings = self.opened(streams)
        if settled and (once is not None or prepared is not None or not all(
                type(rings.get(name)) in (Ring, JoinedRing) and rings[name].multicast is None
                for name in settled)):
            raise NotImplementedError(f"{self.name} reads settled streams ahead of its wait from plain "
                                      "rings of its program's own alone, under no once streams or "
                                      f"rewriting producer: {sorted(settled)} of {sorted(rings)}")
        held = {} if once is None else self.opened(once)
        rewrites = () if prepared is None else tuple(ring.stages for ring in rings.values())
        staging = self.output_staging(outputs, consumers, chunks)
        forms = tuple(map(Output.of, outputs))
        # A balanced tail's partials moved in bulk through its first output's staging bytes where they hold
        # them (`bulk_exchange`, `stores.exchanged`), with their barriers (`persist_scratch`'s).
        moving = exchanged and self.bulk_exchange
        union = (exchanged_staging(staging[0], consumers, Output.of(outputs[0]).shape[0])
                 if moving and outputs else None)
        if union is not None:
            staging = [union, *staging[1:]]
        barriers = [exchange_barriers(consumers)] if moving else []
        # Ping-pong's turns on the tensor cores (`persistent.consumed`'s `turns`), named on a GPU.
        turns = [self.turn_barriers(consumers, named=not interpret)] if pingpong else []

        def loading(masked):
            visit = (functools.partial(loads_rewritten, rings, masked, prepared)
                     if masked and prepared is not None else
                     functools.partial(loads, rings, once=held, settled=settled,
                                       waited=functools.partial(bodies.wait, interpret)))
            loaded, turned = persistent.tiled(tiles, schedule, visit, axis=axis)
            bodies.released(interpret)
            drain(rings.values(), loaded)
            drain(held.values(), turned)

        def consuming(smems, turns, exchanges, read):
            return self._tiled(read, held, tiles, schedule, issue, finish, smems, axis=axis,
                               interpret=interpret, in_flight=in_flight, unrolled=unrolled, turns=turns,
                               forms=forms, exchanges=exchanges)

        def scoped(*refs):
            smems, rest = list(refs[:len(staging)]), refs[len(staging):]
            exchanges = None
            if barriers:
                held, rest = rest[0], rest[1:]
                if union is not None:
                    (smems[0], moved) = smems[0]
                    exchanges = (moved, held)
            # The consumers wait for each rewritten slot's publish in its loads' place (`prepared`).
            masked = dict(zip(rings, rest[len(turns):], strict=True)) if rewrites else {}
            read = {name: _published(ring, masked[name]) for name, ring in rings.items()} if masked else rings
            consumer = consuming(smems, rest[0] if turns else None, exchanges, read)
            self.scheduled(consumers, consumer, functools.partial(loading, masked), floor=producer,
                           producer_waits=bool(settled))

        swizzling.run_scoped(scoped, *staging, *barriers, *turns, *rings_published(rewrites),
                             collective_axes="wg")

    def _tiled(self, rings: dict[str, Ring], held: dict[str, Ring], tiles: tuple[int, ...],
               schedule: Callable, issue: Callable, finish: Callable, smems, *, axis: str, interpret: bool,
               in_flight: int, unrolled: bool, turns=None, forms: tuple[Output, ...] = (),
               exchanges: tuple | None = None) -> Callable:
        """`persist`'s consumers: each walks its tiles' steps at a counter running across the tiles
        (`_tile_walk`), their once streams' slots (`held`) at each tile's turn, and stores its outputs
        (`_stores`), each tile its owner's alone at `turns` (ping-pong, `persistent.consumed`'s); the rings
        are left as `_ended` leaves them."""
        def run(index):
            store = self._stores(smems, index, forms, exchanges)

            def walking(counter, scheduled: persistent.Scheduled, done):
                # `counter`: the step every ring is at; `done`: the tile's turn, its once slots'.
                return self._tile_walk(rings, counter, scheduled, index, interpret=interpret,
                                       in_flight=in_flight, unrolled=unrolled,
                                       once=self._tile_once(held, scheduled.once, done, index))

            paired = None if turns is None else Turns(self, turns, index, named=not interpret)
            ended, turned = persistent.consumed(self, tiles, schedule, issue, finish, store, index, walking,
                                                axis=axis, turns=paired)
            self._ended(rings, ended, index, held=held, turned=turned)
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)

        return run

    def _tile_once(self, held: dict[str, Ring], views: Mapping, done, wg) -> tuple[Callable, Callable] | None:
        """Consumer `wg`'s once streams of a persistent tile at its turn `done` (`PersistentWalk`'s): its
        slots taken as a plain walk's are at turn 0 (`taken_once`, loaded by the producer, `rings.loads`, or
        a loading consumer), and given back after its walk; None where the tile holds none."""
        if not held:
            return None
        return (functools.partial(self.taken_once, held, views, wg, done),
                functools.partial(released_once, held, done))

    def _stores(self, smems, index, forms: tuple[Output, ...] = (), exchanges: tuple | None = None) -> Stores:
        """Consumer `index`'s `store(output, value, ref, place)` (`persist`'s): its share of each output
        staged in chunks (`output_staging`: two buffers of `staged_columns`, `smems`), written from its
        issuer's layout (`Issuer.written`) or by its form's packing (`forms`, `stores.Output.write`, packed
        `divisor` tile columns a stored column, perhaps transposed), and stored by TMA, waiting only for a
        buffer's last store to read it before it writes it again (`stores.staged_chunks`,
        `stores.buffer_waits`); with its share of a balanced tail's exchange buffers where given
        (`exchanges`: the consumers' fp32 chunks and barriers, `Stores.partials`)."""
        def store(output, value, ref, place, within=None):
            form = forms[output] if forms else None
            if form is None:
                staged_chunks(smems[output].at[index], value, ref, place, write=self.written, within=within)
                return
            if form.write is not None and isinstance(ref, Scattered):
                raise ValueError("a scattered output's rows land a row at a time as computed, no write of "
                                 "its own")
            staged_chunks(smems[output].at[index], value, ref, place, write=form.write or self.written,
                          divisor=form.divisor, transposed=form.transposed, narrowed=form.narrowed,
                          within=within)

        if exchanges is None:
            return Stores(store)
        moved, barriers = exchanges
        return Stores(store, PartialBuffers(moved.at[index], barriers, 2 * index))

    def _tile_walk(self, rings: dict[str, Ring], counter, scheduled: persistent.Scheduled, wg, *,
                   interpret: bool, in_flight: int, unrolled: bool,
                   once: tuple[Callable, Callable] | None = None) -> persistent.PersistentWalk:
        """`persist`'s walk of one `scheduled` tile's steps for consumer `wg` (`persistent.PersistentWalk`:
        its one step or its segments), the rings at `counter`, each step's index counted from the tile's
        first, over the streams the layout gives the tile (`_tile_streams`: its steps where it is active, an
        inactive tile's none, as a loading consumer primes them where the tile is visited), its `once` slots
        acquired and released (`_tile_once`). Its segments are read against the steps the schedule states
        (`persistent.segmented`'s check where they are known; masked first, a literal count was a value no
        check reads); its one step walks its active steps, a traced count, as it compiled before that check
        (walked at the schedule's literal count, a Hopper's blockwise-scaled FP8 product spilled at every
        tile and found no config)."""
        steps, walked = scheduled.steps, jnp.where(scheduled.active, scheduled.steps, 0)
        streams = self._tile_streams(rings, counter, walked, scheduled.views, wg)

        def walk(step, start, shapes, *, initial=None, **given):
            # A step's products, the streams it reads ahead and those it defers (`walk`'s), as the issuing
            # body states them.
            segments = persistent.at_counter(persistent.segmented(step, steps, walked), counter)
            return self.walk(streams, segments, start, shapes, interpret, in_flight=in_flight,
                             initial=initial, unrolled=unrolled, **given)

        acquire, release = once if once is not None else (None, None)
        return persistent.PersistentWalk(walk, acquire=acquire, release=release)

    def _tile_streams(self, rings: dict[str, Ring], counter, steps, views: dict,
                      wg) -> "dict[str, Ring] | Feed":
        """The streams a tile's walk reads (`_tile_walk`): the rings, which the producer loads from
        `views`."""
        del counter, steps, views, wg
        return rings

    def _ended(self, rings: dict[str, Ring], end, wg, *, held: dict[str, Ring], turned) -> None:
        """Consumer `wg`'s rings after `persist`'s last tile, at counter `end`, and its once rings (`held`)
        at turn `turned`: the producer drains them."""
        del rings, end, wg, held, turned

    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[Product] = (), reads_ahead: tuple[str, ...] = (),
                deferred: Sequence[str] = (), drain: Callable | None = None
                ) -> tuple[C, tuple[jax.Array, ...]]:
        """`mosaic.Family.walk`, its steps reading `reads_ahead`'s streams a step early beside its declared
        products' (`Slots.following`, `Slots.own`): a consumer rewriting its rows of the next step's slot in
        shared memory while this step's products run (its own writes published by `plgpu.commit_smem`, the
        warpgroup's), so its products read the stage as a plain product's (warpgroup MMA's SS form)."""
        return self._walked(streams, segments, start, shapes, interpret, first=first, in_flight=in_flight,
                            initial=initial, unrolled=unrolled, products=products, reads_ahead=reads_ahead,
                            deferred=deferred, drain=drain)

    def _walked[C](self, streams: dict[str, Ring], segments, start: C, shapes: tuple, interpret: bool, *,
                   first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                   freed: Callable | None = None, unrolled: bool = False,
                   products: Sequence[Product] = (), reads_ahead: tuple[str, ...] = (),
                   deferred: Sequence[str] = (), drain: Callable | None = None
                   ) -> tuple[C, tuple[jax.Array, ...]]:
        """`walk`, `freed(counter)` run after each step's slots are given back (step `counter`'s). Each
        segment walks its steps a step a trip or, `unrolled`, a rotation of the rings (`stepping`). A step
        issuing a product ahead (`Product.ahead`) holds the next step's slot of its stream beside its own,
        so the rings hold two steps' slots at least (`Tiles.stages`' floor, `ahead_stages`), and tests where
        it stands in its range (`Slots.first`, `more`): its own slots read where it is the first, the next's
        where more follow, each under its guard, which a count of its emission reads by the step's place
        (`emission`'s place guards). Each step marked (`stepped`). A walk of no rings (one whose every
        operand is a once stream, `Walk.once`) turns one slot deep.

        A walk `deferred` some streams issues each step's product of them at the next step's start, from
        that step's slot of the stream before (`Slots.previous`), so it runs under the next step's work that
        reads no accumulator it writes (FlashAttention 3's PV under the next logits' softmax: ptxas
        serializes every wgmma where an instruction reads an accumulator one in flight writes, C7514, as an
        ahead step's softmax of its own logits did beside the next's issued into them). The stream's slot
        of a step is given back by the next step, once its products are done; after the walk's last segment
        `drain(slots, carry, accumulators) -> (carry, accumulators)` issues the last step's (its `slots` the
        step after the last's, `previous` the last's), its products awaited and its slots given back, under
        no guard: a walk deferred takes at least one step, its segments contiguous."""
        segments = stepped(segments)
        ahead = tuple(dict.fromkeys((*ahead_streams(products), *reads_ahead)))
        # The walk turns over its deepest ring's slots (`rings.rotation`), each ring at its own turn of it;
        # what a step holds past it, every ring holds.
        stages, rotation = min((ring.stages for ring in streams.values()), default=1), rings_rotation(streams)
        if not 0 <= in_flight < stages:
            raise ValueError(f"a walk keeps fewer steps' products in flight than its rings' {stages} slots, "
                             f"none or some, not {in_flight}")
        # A stream read ahead, or deferred, holds two steps' slots of its ring at once: two at least.
        held = {name: streams[name].stages for name in (*ahead, *deferred) if name in streams}
        if min(held.values(), default=2) < 2:
            raise ValueError(f"a walk reading a step ahead or deferring holds two steps' slots of each of "
                             f"those rings, not {held}")
        if reads_ahead and in_flight:
            raise ValueError(f"a walk rewriting {reads_ahead} a step ahead keeps no step's products in "
                             f"flight past it, not {in_flight}")
        if deferred and (in_flight or ahead or freed is not None or drain is None or not segments):
            raise ValueError(f"a walk deferring {tuple(deferred)} keeps no other product in flight nor reads "
                             "ahead, its rings refilled by a producer, and drains its last step")
        walked_from = segments[0][1] if segments else 0
        # A step's products in flight past it counted by the groups every run of it commits (`sure_commits`)
        # where it issues one ahead under its guard (`Slots.more`, `Issuer.scored`): a count of the next
        # step's logits, which the last step issues none of, left the step before's products in flight as
        # its slots were given back. FlashAttention 3's PV running on under the next step's logits and
        # softmax (`warpgroup_wait<1>`), its values' slot given back a step later.
        counted = sure_commits if ahead else commits

        def given(turn: Turn, *, release: bool = False) -> None:
            # `turn`'s slots given back (`release`: here, a step its products ran past, but the streams it
            # read ahead, given back by the step), then `freed`.
            if release:
                released(streams, turn, rotation, ahead)
            if freed is not None:
                freed(turn.counter)

        def turned(step, lo, hi, index, turn: Turn, carry, accumulators, *, before: int = 0):
            slots = Slots(streams, turn, rotation, ahead, more=index + 1 < hi, first=index == lo,
                          deferred=tuple(deferred), preceded=index > walked_from)
            groups = counted()
            carry, accumulators = step(index, slots, carry, accumulators)
            # The step's product groups (its completion tokens): a step `in_flight` back is done once no
            # more than this step's groups times `in_flight` are pending, however many products a step
            # issues (a walk's steps are one function each, their groups alike).
            groups = counted() - groups
            if not in_flight:
                # The step's products done before its slots are given back.
                self.settled()
                slots.done()
                given(turn)
                return carry, accumulators
            # The step's products run on while the next steps' operands are waited for: the step
            # `in_flight` back, done now, gives back its slots.
            slots.held()
            self.settled(in_flight * groups)
            if before >= in_flight:
                # The step `in_flight` back is the range's too: a rotation's, past its first steps.
                given(turn.back(in_flight, rotation), release=True)
            else:
                pl.when(index >= lo + in_flight)(lambda: given(turn.back(in_flight, rotation), release=True))
            return carry, accumulators

        def drained(lo, hi) -> Callable[[], None]:
            # A segment's last `in_flight` steps' products done and their slots given back, oldest first,
            # before the next segment's steps wait for those slots: its own releases start at its own `lo`.
            def drain():
                self.settled()
                for back in reversed(range(in_flight)):
                    pl.when(hi - back > lo)(lambda back=back: given(Turn.of(hi - 1 - back - first, rotation),
                                                                    release=True))

            return drain

        def drained_deferred(hi, drain: Callable):
            def finish(carry, accumulators):
                # The step after the last's slots: `previous` the last step's, awaited by it.
                turn = Turn.of(hi - first, rotation)
                slots = Slots(streams, turn, rotation, (), first=False, deferred=tuple(deferred),
                              preceded=True)
                carry, accumulators = drain(slots, carry, accumulators)
                self.settled()
                for name in deferred:
                    streams[name].release(turn.back(1, rotation).within(rotation, streams[name].stages))
                return carry, accumulators
            return finish

        loops: list[Loop] = []
        for at, (step, lo, hi) in enumerate(segments):
            run = stepping(functools.partial(turned, step, lo, hi), lo, hi, first, rotation,
                           unrolled=unrolled)
            last = run[-1]._replace(then=drained(lo, hi) if in_flight else None)
            if drain is not None and at == len(segments) - 1:
                last = last._replace(finish=drained_deferred(hi, drain))
            loops += [*run[:-1], last]
        return self.accumulated(tuple(loops), start, shapes, interpret, initial)

    def passed(self, streams, lo, hi, *, first: jax.Array | int = 0, between=None) -> None:
        passed(tuple(streams.values()), lo, hi, first=first, between=between)

    def loaded(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None) -> None:
        self.loading(copies, issued=issued, axes=axes)()

    def loading(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None
                ) -> Callable[[], None]:
        # Each copy issued by TMA now (or cp.async zero-fill where a 2-D view is shorter than its ref along
        # the leading axis), its barrier awaited where the caller awaits (`Family.loading`).
        del axes  # copied into shared memory, bytes whatever their layout
        copies = list(copies)

        @pl.when(issued)
        def _():
            for view, ref, barrier in copies:
                if len(ref.shape) == 2 and view.shape[0] < ref.shape[0]:
                    from dew.nn.kernels.templates import gathered  # it builds on `Ring`

                    gathered.load_padded(view, ref)
                    self.published()
                    plgpu.barrier_arrive(barrier)
                else:
                    plgpu.copy_gmem_to_smem(view, ref, barrier)

        def awaited() -> None:
            for _, _, barrier in copies:
                plgpu.barrier_wait(barrier)

        return awaited

    def stored(self, parts, views, *, smem, wait: bool = True) -> None:
        # An add still reading `smem` (`added`) done first, unless the caller defers and so waits itself
        # (`Family.stored`): waiting here would drain its other tiles' deferred stores too.
        if wait:
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        stored(parts, views, smem=smem, wait=wait)

    def store_wait(self, pending: int) -> None:
        plgpu.wait_smem_to_gmem(pending, wait_read_only=True)

    def visible(self, interpret: bool) -> None:
        # TMA wrote them in the async proxy; the threads' loads read in the generic one (PTX's proxy fence).
        if interpret:
            return
        plgpu.inline_mgpu()(_fenced)()

    def moved_partials(self, summed, partials, opening, opened, first, gathered, store, combine, *,
                       interpret: bool, exchange: PartialBuffers | None) -> tuple[Callable, Callable] | None:
        """`Family.moved_partials`: a tile's fp32 partial moved in bulk where its consumer holds `exchange`
        buffers (a balanced tail's, `stores.PartialBuffers`) and whole chunks of `EXCHANGED_COLUMNS` cover it:
        each program's partial written to its slot a chunk at a time through shared memory by TMA, every write
        landed and its proxy fenced before it arrives, and the last arriver reading each partial's chunk back
        by TMA, the next one's load in flight while it combines the one before, in the programs' order. A
        thread's registers' loads and stores of a 128 x 256 partial (`ST.E.64`, `LD.E.64`) queued on its
        load-store unit: a GH200's tail fixup stalled on it most of its time, long after its walk."""
        if exchange is None or summed.shape[-1] % EXCHANGED_COLUMNS:
            return None
        smem, barriers, base = exchange
        chunks = column_chunks(summed, EXCHANGED_COLUMNS)

        def left(refs, at) -> None:
            # The buffers are its output staging's bytes: its last tile's stores from them read first.
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
            for index, (column, chunk) in enumerate(chunks):
                if index >= 2:
                    # The buffer's copy before last has read it.
                    plgpu.wait_smem_to_gmem(1, wait_read_only=True)
                self.written(smem.at[index % 2], chunk)
                plgpu.commit_smem()
                plgpu.copy_smem_to_gmem(smem.at[index % 2], refs.at[at, :, pl.ds(column, EXCHANGED_COLUMNS)])
            # Every write landed, in the async proxy, before the counter's release in the generic one.
            plgpu.wait_smem_to_gmem(0)
            self.visible(interpret)

        def merged() -> None:
            # The other programs' writes, landed before their release, seen by this one's TMA reads.
            self.visible(interpret)
            # The partials' chunk `source` (0 the first program's, from its slot; then each later program's)
            # loaded into buffer `buffer`, a chunk's sources the programs' order.
            count = gathered - first
            parts = []
            for column, _ in chunks:
                def issue(source, buffer, column=column) -> None:
                    @pl.when(source == 0)
                    def _():
                        plgpu.copy_gmem_to_smem(opening.at[opened, :, pl.ds(column, EXCHANGED_COLUMNS)],
                                                smem.at[buffer], barriers.at[base + buffer])

                    @pl.when(source > 0)
                    def _():
                        plgpu.copy_gmem_to_smem(
                            partials.at[first + source, :, pl.ds(column, EXCHANGED_COLUMNS)],
                            smem.at[buffer], barriers.at[base + buffer])

                def read(buffer):
                    plgpu.barrier_wait(barriers.at[base + buffer])
                    value = plgpu.load(smem.at[buffer], layout=self.layout)
                    # Every thread's read of the buffer done before a later load overwrites it.
                    plgpu.commit_smem()
                    return value

                def step(source, running, issue=issue, read=read):
                    buffer = lax.rem(source, 2)
                    pl.when(source + 1 < count)(lambda: issue(source + 1, 1 - buffer))
                    return combine(running, read(buffer))

                issue(0, 0)
                pl.when(count > 1)(lambda issue=issue: issue(1, 1))
                parts.append(lax.fori_loop(1, count, step, read(0)))
            store(parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1))

        return left, merged

    def added(self, value: jax.Array, view, interpret: bool, *, smem, pending: int = 0) -> None:
        if interpret:
            # Mosaic GPU's interpreter (jax 0.11.2) takes no TMA reduction.
            view[...] = view[...] + value
            return
        # A TMA reduce from `smem` a chunk of its columns at a time (`chunked`), rank-2 as the one-buffer
        # case of a rank-3 `(buffers, rows, cols)` stage (`stores.buffer_waits`, row 5272), with `pending`
        # earlier adds reading their own buffers folded into chunk 0's wait. A chunk's wait no group in
        # flight can exceed is none: the groups in flight are at most the last wait's count and the chunks
        # committed since (`in_flight`), so a wait counting that many retires nothing its last did not (a
        # chunk past the first writing a buffer whose reader chunk 0's wait retired). A buffer's store takes
        # none of the auto barriers around it: the wait that retired its reader and the commit after it each
        # end on a warpgroup barrier of their own.
        buffers = tuple(smem.at[i] for i in range(smem.shape[0])) if smem.ndim == 3 else (smem,)
        chunks = chunked(value, view, buffers[0])
        waits = stores.buffer_waits(len(chunks), len(buffers))
        in_flight = None
        for index, ((piece, place), wait) in enumerate(zip(chunks, waits, strict=True)):
            buf = buffers[index % len(buffers)]
            count = wait + pending if index == 0 else wait
            if in_flight is None or count < in_flight:
                plgpu.wait_smem_to_gmem(count, wait_read_only=True)
                in_flight = count
            plgpu.store(buf, piece, unsafe_no_auto_barrier=True)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(buf, place, reduction_op="add")
            in_flight += 1
