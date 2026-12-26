"""tcgen05's placed mainloops: a walk whose declared products (`mosaic.Product`) a role of their own issues,
a step ahead of the consumers that read their results and give them their left operands, their accumulators
in tensor memory, on the toolkit's tcgen05 rings (`mosaic_sm100.Tcgen05Rings`): the attention forward's rows
(`ROWS`)."""

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation
from dew.nn.kernels.templates import (
    after_walk,
    corrections,
    handoffs,
    mosaic,
    resources,
    rings,
    swizzling,
    walks,
)
from dew.nn.kernels.templates.issuer import ACCUMULATOR_COLUMNS, RegisterHome
from dew.nn.kernels.templates.mosaic_sm100 import (
    STORED,
    TMEM,
    Accumulator,
    Signal,
    Tcgen05ChunksIssuer,
    Tcgen05Rings,
)


@dataclasses.dataclass(frozen=True)
class PlacedSlots:
    """A consumer step's place where its family issues its products on a role of their own
    (`Tcgen05Placed.walk`): its ordinal `n` in its walk (its signals' turn), the constant `turn` of the two
    tiles of logits and weights it reads and writes (the walk steps two a trip; a traced turn picks no
    allocation), whether it is the walk's peeled `first` (a constant) and whether `more` follow, and the pass
    of its segments it is in (`repeat`, its walk's `repeats`). It reads no ring slot
    (`Tcgen05Placed.issuing` does): its slot release is nothing and its value tile none."""
    n: Any
    turn: int
    first: bool
    more: Any
    repeat: Any = 0

    def release(self, name: str) -> None:
        del name

    def __getitem__(self, name: str) -> None:
        del name


class Tcgen05Placed(Tcgen05Rings):
    """tcgen05's rows: a walk on tcgen05's 128-row products issued by their own warp (`issuing`) a step ahead
    of the consumer warpgroup, a query row a thread in tensor memory's layout (`TMEM`), declared products
    (`mosaic.Product`) on the issuing role. Each step the issuer issues the next key tile's logits into one
    of two accumulators and, once the consumer writes the step's weights narrowed into one of two tiles, the
    weighted values onto sums kept in tensor memory across the walk (`accumulated`), rescaled there by the
    consumer; each hand-off its own signal (`scored`, `weighed`, `summed`) waited at its turn's phase, no
    commit of one behind a wait on another's barrier. Up to two consumer warpgroups (`consumers`), each a
    query tile's walk over the one key walk, products issued in turn, tensor memory holding both's
    accumulators (`product_columns`); loads the producer warp's, products the issuer warp's (`roles`)."""

    name = "tcgen05.rows"
    places_on_role = True
    issues_ahead = True
    rescales_kept = True
    rescale_columns = corrections.RESCALED_COLUMNS
    rewalks = False
    consumers = 2
    product_control = Tcgen05ChunksIssuer.product_control

    products_in = Tcgen05ChunksIssuer.products_in
    _scoped = Tcgen05ChunksIssuer._scoped

    @property
    def walked_rows(self) -> int:
        # A swizzle tile's rows of a 16-bit stream: its weights' depth in tensor memory, its logits' columns.
        return 64

    @property
    def layout(self) -> plgpu_core.SomeLayout:
        return TMEM

    @property
    def row(self):
        return TMEM.reduce(1)


    @property
    def column(self):
        return TMEM.reduce(0)

    @property
    def prologue_home(self) -> RegisterHome:
        # A query prologue's 64 rows at a time in the WGMMA layout, a row across four lanes: in its own
        # layout, a row a thread, a 128-row tile's every column a thread's, and a width's sides too.
        wgmma = plgpu.Layout.WGMMA
        return RegisterHome(wgmma, wgmma.reduce(1), wgmma.reduce(0), 64, ACCUMULATOR_COLUMNS)

    @property
    def lane_columns(self) -> int:
        # A thread holds its row's every column: no bit of a column's index is its lane's.
        return 0

    def zeros(self, shape: tuple[int, ...]) -> jax.Array:
        return self.full(shape, 0.0)

    def full(self, shape: tuple[int, ...], value: float, dtype=jnp.float32) -> jax.Array:
        # A row's in tensor memory's own layout (a row a thread), as the walk carries it; a tile's a splat
        # its uses lay out.
        found = jnp.full(shape, value, dtype)
        return plgpu.layout_cast(found, self.native_row) if len(shape) == 1 else found

    def iota(self, shape: tuple[int, ...], dimension: int) -> jax.Array:
        # A tile's indices in tensor memory's own layout, as its logits are read; a vector's by inference.
        if len(shape) == 2:
            return plgpu.broadcasted_iota(jnp.int32, shape, dimension, layout=TMEM)
        return super().iota(shape, dimension)

    def keeps_sums(self, width: int) -> bool:
        # Every walk's, in tensor memory (`accumulated`), within the multiprocessor's where its launch's
        # products' columns are (`product_columns`, `MosaicForward._launch_legal`).
        del width
        return True

    def corrects(self, consumers: int, tmem_columns: int, tmem_limit: int) -> bool:
        """Whether this launch places its sums' rescales on a dedicated warpgroup (`corrections.CORRECTION`):
        derived from `consumers == 1` and the rounded TMEM allocation already capping residency to 1 CTA/SM
        against `tmem_limit`, so joining it costs zero residency."""
        return corrections.takes_correction(self, consumers, tmem_columns, tmem_limit)

    def walk_own[R](self, streams, views: dict, own: tuple, streamed: tuple, wg,
                    walk: Callable[..., R], *, between=None, counted=0, common: bool = False) -> R:
        # Its consumer reads no ring (its issuer does): no step it passes.
        del views, wg, between, common
        return walk(streams, *own, streamed[0] - counted)

    def product_scratch(self, consumers: int, widths: tuple[int, ...], lefts: tuple = (),
                        ahead: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                        together: tuple[int, ...] = (), tmem_limit: int | None = None) -> dict:
        # A role's two turns of the product it issues ahead, each its logits' accumulator (`LOGITS`) and
        # over it its one left operand (`WEIGHTS`, 16-bit two to a column): a turn's weights are written once
        # its consumer has read the turn's logits whole into its registers, and the turn's next logits issued
        # after the product reading those weights, the tensor core taking its products in their issue order.
        # Its walk's sums kept across it (`SUMS`); its query tile in tensor memory where tensor memory holds
        # it beside them (`QUERY`, 16-bit two to a column), so each key tile's logits product reads Q from
        # tensor memory, not shared memory. Hand-offs: the logits' (`scored`, two turns, the issuer's commit),
        # the weights' (`weighed`, two, the consumer's threads, their tensor-memory stores ordered before the
        # products that read them), the sums' (`summed`, two, the commit of the product that last read the
        # turn's weights, its weighted values, `accumulating`), and the query's (`q_ready`, one turn, where
        # `QUERY` is held). The products it places are those alone (`placed_products`).
        del widths, together
        ((logits,), (kept,)) = ahead, sums
        left, *query_left = lefts
        rows, (depth, dtype) = self.rows, left
        scratch = {"scored": tuple(self.signals(2).scratch() for _ in range(consumers)),
                   "weighed": tuple(self.signals(2).scratch() for _ in range(consumers)),
                   "summed": tuple(self.signals(2).scratch() for _ in range(consumers)),
                   LOGITS: tuple(tuple(plgpu.RefUnion(self.tensor_memory((rows, logits)),
                                                      self.tensor_memory((rows, depth), dtype))
                                       for _ in range(2)) for _ in range(consumers)),
                   SUMS: tuple(self.tensor_memory((rows, kept)) for _ in range(consumers))}
        if query_left:
            ((q_width, q_dtype),) = query_left
            scratch[QUERY] = tuple(self.tensor_memory((rows, q_width), q_dtype) for _ in range(consumers))
        held = tuple(scratch[name] for name in (LOGITS, SUMS, QUERY) if name in scratch)
        cols = resources.tensor_memory_columns(held)
        limit = (tmem_limit if tmem_limit is not None else generation.gpu_target().tmem_columns) or 0
        if self.corrects(consumers, cols, limit):
            scratch[FACTORS] = corrections.factors(rows).scratch()
        return scratch

    def product_columns(self, products: tuple | None) -> int:
        if products is None:
            return 0
        scratch = self.product_scratch(*products)
        held = tuple(scratch[name] for name in (LOGITS, SUMS, QUERY) if name in scratch)
        return resources.tensor_memory_columns(held)

    def product_shared(self, scratch) -> tuple:
        # Its accumulators and tiles are tensor memory; its hand-offs' barriers and factor staging shared
        # memory.
        barriers = tuple(barrier for name in ("scored", "weighed", "summed")
                         if name in scratch for barrier in scratch[name])
        return (*barriers, *scratch.get(FACTORS, ()))

    def product_addresses(self, products: tuple | None) -> int:
        return 0 if products is None else resources.TMEM_ADDRESS_BYTES

    def _signals(self, consumer: int | None = None) -> tuple[Signal, Signal, Signal]:
        """A consumer's hand-offs (`product_scratch`'s), the building role's where None: the logits', the
        weights', the sums'."""
        found, role = self._scoped(), mosaic.ROLE.get() if consumer is None else consumer
        return (self.signals(2).opened(found["scored"][role]), self.signals(2).opened(found["weighed"][role]),
                self.signals(2).opened(found["summed"][role]))

    def _factors(self) -> handoffs.AsyncRef:
        """The correction warpgroup's factor hand-off (`product_scratch`'s `FACTORS`)."""
        return corrections.factors(self.rows).opened(*self._scoped()[FACTORS])

    def _turns(self, name: str, consumer: int | None = None) -> tuple[Accumulator, ...]:
        """A consumer's two turns of the `name` tiles (`product_scratch`'s `LOGITS`, or the `WEIGHTS` over
        them), the building role's where None, each its scope's shape and dtype."""
        role = mosaic.ROLE.get() if consumer is None else consumer
        refs = tuple(turn[name == WEIGHTS] for turn in self._scoped()[LOGITS][role])
        return tuple(Accumulator(ref, tuple(ref.shape), dtype=ref.dtype) for ref in refs)

    def scored(self, declared: mosaic.Product, lhs, index, slots, shape: tuple[int, int], *, pending: int
               ) -> jax.Array:
        # The issuer's logits of the step (`issuing`), awaited at its turn and read in tensor memory's own
        # layout from its turn's accumulator, its signal exact whatever is in flight (`pending`).
        del lhs, index, shape, pending
        scored, _, _ = self._signals()
        scored.wait(scored.turn(slots.n))
        return self.read(self._turns(declared.into)[slots.turn], layout=TMEM)

    def accumulating(self, declared: mosaic.Product | None, slots, inline: Callable) -> Callable:
        # The step's weights given the issuer: written narrowed into their turn's tile once the weighted
        # values that last read it are done (two steps back, `summed` at that turn), the sums taken by the
        # step's factor in place a block of columns at a time where its product adds onto them (`declared`'s
        # `accumulate`) once the step before's weighted values are done, both published together (`weighed`);
        # the walk's first step rescales nothing (its sums are the issuer's first product's, fresh). A step
        # whose factor moves no row (`Taken.moves`, no row's maximum moved) waits on no product of the
        # step before: its softmax runs under that step's weighted values.
        del inline
        _, weighed, summed = self._signals()
        adds = declared is not None and declared.accumulate
        correcting = FACTORS in self._scoped()

        def accumulate(acc, scale, parts, value):
            del value
            (weights,) = parts
            if not slots.first:
                pl.when(slots.n >= 2)(lambda: summed.wait(summed.turn(slots.n - 2)))
            self.write(self._turns(WEIGHTS)[slots.turn], weights)
            if correcting:
                if slots.first or not adds:
                    weighed.published(weighed.turn(slots.n))
                    return acc
                # The step before's factor turn, its buffer the other of the step's weights' turn.
                factor = (self.full((self.rows,), 1.0) if scale is None or scale.factor is None
                          else scale.factor)
                self._factors().put(rings.Turn(slots.n - 1, 1 - slots.turn, (slots.n - 1) // 2), factor)
                return acc
            if scale is not None and adds and not slots.first:
                # A pass over the sums in tensor memory only where the step moves some row's (`Taken.moves`):
                # most steps of a long row move none (one warpgroup vote, `bar.red.or.pred`).
                def rescaled():
                    summed.wait(summed.turn(slots.n - 1))
                    corrections.rescaled(self, acc, scale)

                pl.when(after_walk.stepwise(scale.moves))(rescaled)
            weighed.published(weighed.turn(slots.n))
            return acc

        return accumulate

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool,
                       initial: tuple | None = None) -> tuple[C, tuple]:
        # The walk's sums kept in the role's tensor memory across it (`product_scratch`'s `sums`), the
        # issuer's products onto them, its first fresh (`issuing`): no initial value but the walk's empty
        # start (its launch's legality, `MosaicForward.refusal`); read past the walk a block of columns at a
        # time where stored (`walks.Kept`, `stored`).
        del interpret, initial
        found, role = self._scoped(), mosaic.ROLE.get()
        (shape,) = shapes
        sums = (Accumulator(found[SUMS][role], shape),)
        return rings.looped(segments, start, sums), tuple(walks.Kept(acc, layout=STORED) for acc in sums)

    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[mosaic.Product] = (),
                reads_ahead: tuple[str, ...] = (), deferred: Sequence[str] = (),
                drain: Callable | None = None) -> tuple[C, tuple]:
        # The consumer's walk of its one segment: no ring of its own (the issuer reads them, `issuing`), each
        # step at its ordinal (its signals' turn), its first peeled from the rest (it awaits no sums before it
        # and rescales none), the rest two a trip (its tiles' turns constants), an even count's last alone;
        # each marked (`mosaic.stepped`); then the last step's weighted values awaited.
        if reads_ahead or deferred or drain is not None:
            raise NotImplementedError(f"{self.name} issues its products on a role: none read early or late")
        del streams, first, in_flight, unrolled, products
        ((step, lo, hi),) = mosaic.stepped(segments)
        count = hi - lo

        def placed(index, carry, accumulators, *, turn: int, opening: bool = False):
            return step(index, PlacedSlots(index - lo, turn, opening, index + 1 < hi), carry, accumulators)

        def trip(pair, carry, accumulators):
            carry, accumulators = placed(lo + 1 + 2 * pair, carry, accumulators, turn=1)
            return placed(lo + 2 + 2 * pair, carry, accumulators, turn=0)

        def last(_, carry, accumulators):
            return placed(hi - 1, carry, accumulators, turn=1)

        loops = (rings.Loop(functools.partial(placed, turn=0, opening=True), lo, jnp.minimum(lo + 1, hi)),
                 rings.Loop(trip, 0, jnp.maximum(count - 1, 0) // 2),
                 rings.Loop(last, 0, jnp.where((count > 0) & (count % 2 == 0), 1, 0)))
        carry, kept = self.accumulated(loops, start, shapes, interpret, initial)
        _, _, summed = self._signals()
        # Its last two steps' weighted values, each turn's last phase observed in order; and the correction
        # warpgroup's give-backs of the last factors it put (a factor a step past the first).
        for back in (2, 1):
            pl.when(count >= back)(lambda back=back: summed.wait(summed.turn(count - back)))
        if FACTORS in self._scoped():
            self._factors().drain(jnp.maximum(count - 1, 0))
        # A walk of no step: its sums no product's, zeros (a sink's state scales them by its own total).
        pl.when(count <= 0)(lambda: self.zeroed(kept))
        return carry, kept

    def zeroed(self, kept: tuple) -> None:
        """The sums `kept` in tensor memory (`walks.Kept`'s) written zeros: a walk's no product wrote."""
        for sums in kept:
            width = sums.acc.shape[1]
            for column in range(0, width, corrections.RESCALED_COLUMNS):
                zeros = jnp.zeros((self.rows, min(corrections.RESCALED_COLUMNS, width - column)))
                self.write(sums.acc, plgpu.layout_cast(zeros, TMEM), first=column)
        plgpu.commit_tmem()

    def correcting(self, lo, hi, value_width: int) -> None:
        """The correction warpgroup's walk of steps `lo + 1` to `hi`: takes each step's rescale factor from
        the softmax warpgroup (`corrections.factors`, given back once read, which the softmax drains past its
        walk), rescales `SUMS` in tensor memory once the previous step's weighted values are done (`summed`)
        where any row's factor differs from 1, and publishes `weighed` to the issuer."""
        count = hi - lo
        _, weighed, summed = self._signals(0)
        factors = self._factors()
        sums = Accumulator(self._scoped()[SUMS][0], (self.rows, value_width))

        def step(n, factor_slot: int):
            turn = rings.Turn(n - 1, factor_slot, (n - 1) // 2)
            factor = plgpu.load(factors.get(turn), layout=self.native_row, optimized=False)
            factors.release(turn)

            def rescaled():
                summed.wait(summed.turn(n - 1))
                corrections.rescaled(self, sums, lambda acc: acc * factor[:, None])

            pl.when(after_walk.stepwise(jnp.any(factor != 1.0)))(rescaled)
            weighed.published(weighed.turn(n))

        def trip(pair, carry, accumulators):
            step(1 + 2 * pair, 0)
            step(2 + 2 * pair, 1)
            return carry, accumulators

        def last(_, carry, accumulators):
            step(count - 1, 0)
            return carry, accumulators

        loops = (rings.Loop(trip, 0, jnp.maximum(count - 1, 0) // 2),
                 rings.Loop(last, 0, jnp.where((count > 1) & (count % 2 == 0), 1, 0)))
        rings.looped(loops, None, ())

    def issuing(self, streams, products: Sequence[mosaic.Product], lo, hi, *, first,
                lefts: Sequence[Mapping], ready: Sequence, reaches: Sequence[tuple] | None = None) -> None:
        # Once every consumer's query is in (`ready`, one a consumer), the walk's steps as `issued` runs them,
        # each product's operands' slots given back by its commit (`CommittedRing`): a step's key slot taken
        # once for every consumer's logits, fresh into each one's turn's accumulator, then its value slot once
        # for each one's weighted values onto its sums as it gives the step's weights (its logits' turn free
        # then: it read it before giving the step before's weights), but at its walk's first step, whose sums
        # are its product's alone. Consumers' own steps `reaches` within the program's `lo` to `hi`: a
        # consumer's products issued at its own steps alone, at its own turn's parity, two consumers' query
        # tiles of 128 rows over one key walk in turn.
        scores, weighted = placed_products(products)
        keys, values = streams[scores.right], streams[weighted.right]
        served = range(len(lefts))
        reaches = tuple(reaches) if reaches is not None else ((lo, hi),) * len(lefts)
        signals = tuple(self._signals(consumer) for consumer in served)
        logits = tuple(self._turns(scores.into, consumer) for consumer in served)
        weights = tuple(self._turns(WEIGHTS, consumer) for consumer in served)
        found = self._scoped()
        held = found[weighted.into][:len(lefts)]
        sums = tuple(Accumulator(each_held, tuple(each_held.shape)) for each_held in held)
        if QUERY in found:
            lhs = tuple(Accumulator(found[QUERY][c], tuple(found[QUERY][c].shape),
                                    dtype=found[QUERY][c].dtype) for c in served)
        else:
            lhs = tuple(left[scores.left] for left in lefts)

        def each(index, turn: int, consumer: int, issue: Callable[[jax.Array, int], None]) -> None:
            # A consumer's product of step `index`: at the program's own turn where it walks every step (one
            # consumer's), else where its walk takes the step, at its own step's parity: one branch of the two
            # parities, which a count of its work takes once (`emission`'s envelope of a conditional's arms,
            # where two guarded issues each counted their product: a B200's two-consumer step read twice its
            # products a key tile).
            start, end = reaches[consumer]
            if len(lefts) == 1:
                issue(index - start, turn)
                return
            n = index - start
            pl.when((index >= start) & (index < end))(
                lambda: lax.cond(n % 2 == 0, lambda: issue(n, 0), lambda: issue(n, 1)))

        def score(index, turn: int) -> None:
            ring = keys.turn(index - first)
            right = keys.acquire(ring)
            right = right.T if scores.transposed else right
            for consumer in served:
                def logit(n, own, consumer=consumer):
                    self.products(logits[consumer][own], lhs[consumer], right, accumulate=False)
                    scored = signals[consumer][0]
                    scored.committed(scored.turn(n))

                each(index, turn, consumer, logit)
            keys.release(ring)

        def weigh(index, turn: int) -> None:
            # The value slot, awaited after a single consumer's weights and before multiple consumers'
            # (each waits at its own step).
            ring = values.turn(index - first)
            right = None if len(lefts) == 1 else values.acquire(ring)
            for consumer in served:
                def weighted_values(n, own, consumer=consumer):
                    _, weighed, summed = signals[consumer]
                    weighed.wait(weighed.turn(n))
                    taken = values.acquire(ring) if right is None else right
                    self.products(dataclasses.replace(sums[consumer], accumulate=n > 0),
                                  weights[consumer][own], taken)
                    summed.committed(summed.turn(n))

                each(index, turn, consumer, weighted_values)
            values.release(ring)

        for barrier in ready:
            plgpu.barrier_wait(barrier)
        if QUERY in found:
            for c in served:
                start, end = reaches[c]
                pl.when(start < end)(
                    lambda c=c: plgpu.async_copy_smem_to_tmem(lefts[c][scores.left], found[QUERY][c]))
        rings.looped(issued(score, weigh, lo, hi, marks=len(lefts)), None, ())

    def stored_row(self, vector: jax.Array, smem) -> jax.Array:
        """`vector` `[rows]` in the epilogue's row layout (`STORED.reduce(1)`), relayed through `smem` once
        so `stored` scales each read-out block in registers rather than round-tripping the sums through
        tensor memory."""
        smem[...] = vector
        plgpu.commit_smem()
        return plgpu.load(smem, layout=STORED.reduce(1), optimized=False)

    def stored(self, parts, views, *, smem, wait: bool = True, pending: int | None = None) -> None:
        # Sums kept past the walk (`walks.Kept`), each in turn, read out a swizzle tile of columns at a time
        # in the epilogue's layout (`STORED`; one taking no view of its columns whole, in its own,
        # `Accumulator.whole`, its stage holding it), taken by their scale in registers (`stored_row`) into
        # `smem`, and stored a stage of columns at a time (the whole where `smem` holds them, sub-tiled where
        # it is narrower), avoiding a full TMEM write-back and re-read; every other part as a register
        # family's.
        if not any(isinstance(part, walks.Kept) for part in parts):
            return super().stored(parts, views, smem=smem, wait=wait, pending=pending)
        if isinstance(smem, tuple):
            return self.stored_apart(parts, views, smem, wait=wait, pending=pending)
        if pending is not None:
            self.store_wait(pending)
        dtype, stage = smem.dtype, smem.shape[1]
        tile = min(stage, swizzling.swizzle_columns(dtype, swizzling.swizzle_for(dtype, stage)))
        for index, (kept, view) in enumerate(zip(parts, views, strict=True)):
            acc = kept.acc
            read = tile if acc.whole is None else acc.shape[1]
            for column in range(0, acc.shape[1], stage):
                if wait or index or column:
                    # The stage's last copy out read before it is written again.
                    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                for part in range(0, min(stage, acc.shape[1] - column), read):
                    value = self.read(acc, first=column + part, columns=read)
                    if kept.scale is not None:
                        value = kept.scale(value, column + part)
                    smem[:, pl.ds(part, read)] = value.astype(dtype)
                if kept.staged is not None:
                    plgpu.commit_smem()
                    kept.staged(smem)
                plgpu.commit_smem()
                whole = stage >= acc.shape[1]
                plgpu.copy_smem_to_gmem(smem, view if whole else view.at[:, pl.ds(column, stage)])
        if wait:
            # Its reads of `smem` alone, as `stores.stored` waits: a reader of its writes waits in `visible`.
            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        return None


LOGITS, WEIGHTS, SUMS, QUERY, FACTORS = "logits", "weights", "sums", "query", "factors"
"""The scratch of tcgen05's rows' products (`Tcgen05Placed.product_scratch`): the logits' two accumulators,
the weights' two tiles, the sums kept across the walk, the optional query tile in tensor memory, and the
correction warpgroup's rescale-factor staging; a declared product's by its accumulator (`placed_products`)."""

def placed_products(products: Sequence[mosaic.Product]) -> tuple[mosaic.Product, mosaic.Product]:
    """The two products of a walk tcgen05's rows place (`Tcgen05Placed.issuing`), FlashAttention 4's: the
    logits, fresh each step from a program tile, issued a step ahead (`mosaic.Product.ahead`); the weighted
    values onto the sums across the walk, their left the consumer's weights; any other products raise."""
    ahead = [product for product in products if product.ahead]
    given = [product for product in products if product.left is None and not product.ahead]
    if not (len(products) == 2 and len(ahead) == len(given) == 1 and ahead[0].left is not None
            and (ahead[0].into, ahead[0].accumulate) == (LOGITS, False)
            and (given[0].into, given[0].accumulate) == (SUMS, True)):
        raise ValueError(f"tcgen05's rows place a walk's logits issued ahead into {LOGITS!r} and its "
                         f"weighted values onto its {SUMS!r} alone, not {products}")
    return ahead[0], given[0]


def issued(score: Callable, weigh: Callable, lo, hi, *, marks: int = 1) -> tuple[rings.Loop, ...]:
    """The issuer's walk of steps `lo` to `hi` (`Tcgen05Placed.issuing`) as the loops it runs in turn
    (`rings.Loop`): each step's next logits `score(index + 1, turn)` before its weighted values
    `weigh(index, turn)`, its turn (its parity among its two tiles) a constant; the first step with its own
    logits too, then two steps a trip, an odd count's step before its last, the last's weighted values alone.
    Each step's weighted values marked (`mosaic.step_index`) so a count of work by emission reads a step a
    mark, `marks` of them where a step issues as many consumers' products (a step of each consumer's walk, as
    the launch states its steps, `TileWalk.holders`); the first step's two logits and the last's none read as
    its steady step's (`emitted.Role.step`)."""
    count = hi - lo

    def weighed(index, turn: int) -> None:
        for _ in range(marks):
            index = mosaic.step_index(index)
        weigh(index, turn)

    def opening(index, carry, accumulators):
        score(index, 0)
        pl.when(index + 1 < hi)(lambda: score(index + 1, 1))
        weighed(index, 0)
        return carry, accumulators

    def trip(pair, carry, accumulators):
        index = lo + 1 + 2 * pair
        score(index + 1, 0)
        weighed(index, 1)
        score(index + 2, 1)
        weighed(index + 1, 0)
        return carry, accumulators

    def odd(_, carry, accumulators):
        score(hi - 1, 0)
        weighed(hi - 2, 1)
        return carry, accumulators

    def last(_, carry, accumulators):
        lax.cond(count % 2 == 0, lambda: weighed(hi - 1, 1), lambda: weighed(hi - 1, 0))
        return carry, accumulators

    return (rings.Loop(opening, lo, jnp.minimum(lo + 1, hi)),
            rings.Loop(trip, 0, jnp.maximum(count - 2, 0) // 2),
            rings.Loop(odd, 0, jnp.where((count > 2) & (count % 2 == 1), 1, 0)),
            rings.Loop(last, 0, jnp.where(count > 1, 1, 0)))


ROWS = Tcgen05Placed()
"""tcgen05's rows: the attention mainloop's walk on 128-row products a warp issues (row 5368)."""
