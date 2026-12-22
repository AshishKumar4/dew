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
    PAIRED,
    STORED,
    TMEM,
    Accumulator,
    Signal,
    Signals,
    Tcgen05ChunksIssuer,
    Tcgen05Rings,
    column_span,
    operand,
)


@dataclasses.dataclass(frozen=True)
class PlacedSlots:
    """A consumer step's place where its family issues its products on a role of their own
    (`Tcgen05Placed.walk`): its ordinal `n` in its walk (its signals' turn), the constant `turn` of the two
    tiles of logits and weights it reads and writes (the walk steps two a trip; a traced turn picks no
    allocation), whether it is the walk's peeled `first` (a constant) and whether `more` follow, and the pass
    of its segments it is in (`repeat`, `Tcgen05Walked.walk`'s `repeats`). It reads no ring slot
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


COMPUTE = 2
"""The compute warpgroups of tcgen05's keys first (`Tcgen05KeysFirst`), taking a walk's steps in turn
(FlashAttention 3's ping-pong): one warpgroup is a warp on each of a multiprocessor's four schedulers, whose
latencies no other warp hides, and it waits for each step's products."""

TURNS = 2
"""The turns of a walked placement's fresh products (`Tcgen05Walked`), a step's parity: the step its compute
warpgroup reads and the next, which the issuer issues a step ahead."""

SCORES, COTANGENTS, DK, DV, DQ = "logits", "cotangents", "dk", "dv", "dq"
PART = 16
"""The columns of its turn a placed walk's consumer reads at once (`attention_mosaic_dq._placed_dq_step`'s
keys, `Tcgen05Walked.step_part`'s queries)."""
"""The scratch of tcgen05's walked placements (`Tcgen05Walked.product_scratch`): the scores' and their
cotangents' two accumulators each (keys first `Sᵀ` and `dPᵀ`, queries first `S` and `dP`), a turn a step's
parity, the lefts their kept products read written narrowed over each turn's first half, a fused walk's
step's dQ over the turns once their products are read (a half of its columns each, `DQ`); the sums kept
across the walk (keys first dK and dV, queries first dQ)."""

STAGED = {SCORES: "staged_logits", COTANGENTS: "staged_cotangents"}
"""A walk staging its lefts (`Tcgen05Walked.staged_lefts`): each turn's narrowed scores' and cotangents'
shared-memory operand (`Tcgen05PairedKeys64.product_scratch`), by the accumulator they narrow."""


@dataclasses.dataclass(frozen=True)
class WalkedProducts:
    """The products an attention backward's walk tcgen05 places (`walked_products`), FlashAttention 4's:
    the scores and their cotangents (`ahead`), fresh each step from resident tiles, issued a step ahead; the
    products onto sums kept across the walk (`kept`), each its left the narrowed ahead product its compute
    warpgroup gives (tcgen05's TS form); and a fused keys-first walk's dQ `= dS K` (`fused`), fresh each
    step, its left staged in shared memory, its right the resident keys."""

    ahead: tuple[mosaic.Product, ...]
    kept: tuple[mosaic.Product, ...]
    fused: mosaic.Product | None = None

    @property
    def given(self) -> tuple[str, ...]:
        """Each kept product's left: the ahead product whose narrowed turn holds it."""
        return tuple(product.left or "" for product in self.kept)


@dataclasses.dataclass(frozen=True)
class HandOffs:
    """A walked placement's signals (`Tcgen05Walked.product_scratch`): the scores' (`scored`), the given
    lefts' (`formed`), the walk's end (`finished`), and a fused walk's dQ's and its turns' freeing
    (`dq_ready`, `freed`; None where the walk is not fused, `fused`)."""

    scored: Signal
    formed: Signal
    finished: Signal
    dq_ready: Signal | None = None
    freed: Signal | None = None

    def fused(self) -> tuple[Signal, Signal]:
        """A fused walk's dQ's and its turns' freeing; raises where the walk is not fused."""
        if self.dq_ready is None or self.freed is None:
            raise ValueError("a walk that is not fused hands off no dQ")
        return self.dq_ready, self.freed


def walked_products(products: Sequence[mosaic.Product], kept: tuple[str, ...]) -> WalkedProducts:
    """`products` as a walk tcgen05 places (`WalkedProducts`) whose sums are `kept`; raises for any other set:
    fresh products issued ahead from tiles of the program's into `SCORES` and `COTANGENTS` (`SCORES` alone
    where no kept product reads their cotangents: a dK/dV launch's dV pass, `by_output`), a
    product onto each of `kept`'s sums from an ahead product's narrowed turn, at most one fused `DQ`."""
    ahead = tuple(product for product in products if product.ahead)
    summed = tuple(product for product in products if product.accumulate)
    fused = [product for product in products if not product.ahead and not product.accumulate]
    intos = tuple(product.into for product in ahead)
    if not (intos in ((SCORES, COTANGENTS), (SCORES,))
            and all(not product.accumulate and product.left is not None for product in ahead)
            and sorted(product.into for product in summed) == sorted(kept)
            and all(product.left in intos for product in summed)
            and len(fused) <= 1
            and all(product.into == DQ and product.left is not None for product in fused)):
        raise ValueError(f"tcgen05's walked placements issue {SCORES!r} and {COTANGENTS!r} ahead from the "
                         f"program's tiles, a product onto each of {kept} from their narrowed turns and at "
                         f"most a fused {DQ!r}, not {products}")
    return WalkedProducts(ahead, summed, fused[0] if fused else None)


def walked_swizzles(products: Sequence[mosaic.Product], dtype, walked: int, blocks: Mapping[str, tuple]
                    ) -> dict[str, int]:
    """The swizzles of the streams a walk tcgen05 places reads as its kept products' right operands, the
    walked tile their depth (`walked_products`): the widest whose MMA depth group (Mosaic GPU's `K` of `8 x
    swizzle bytes` bits) divides the walked tile (32 bf16 keys or queries a step at 64 bytes, where 128
    took 64; a 64-row step at width 256 passed a B200's block) and whose row its slot's
    columns hold (`blocks`, each stream's `(shape, dtype)`: a pair's CTA holds half a share's columns,
    32 at a 64-wide head)."""
    return {product.right: swizzling.swizzle_for(dtype, walked, blocks[product.right][0][-1])
            for product in products if product.accumulate}


def ahead_alone(products: Sequence[mosaic.Product]) -> tuple[str, ...]:
    """The streams of a walk tcgen05 places (`walked_products`) that its products issued ahead alone read:
    each step's slot given back by their commit, a step before the next step's are issued (`issued`), so one
    slot holds the stream (keys first the logits' queries, queries first the values; at width 256 a second
    slot of the keys-first walk's logits passes a B200's block)."""
    read = {product.right for product in products if not product.ahead}
    return tuple(dict.fromkeys(product.right for product in products
                               if product.ahead and product.right not in read))


class Tcgen05Walked(Tcgen05Placed):
    """tcgen05's walked placements: an attention backward launch's walk on tcgen05's 128-row products, its
    resident side a row each, issued by their own warp (`issuing`). Each step the issuer issues the next
    step's scores and their cotangents (`WalkedProducts.ahead`) into the step's turn (`TURNS`) and, once the
    step's compute warpgroup (`consumers`, in turn) gives their kept products' lefts (written narrowed over
    the turn's own columns), those products onto the sums in tensor memory across the walk (`kept_sums`,
    `accumulated`); each stream's slot given back by the commit of the step's last product reading it. Each
    hand-off its own signal (the scores' `scored`, the lefts' `formed`, the walk's end `finished`)."""

    rescales_kept = False
    # Its compute warpgroups' count the walked launch's own (`MosaicBackward`), not the forward rows' two.
    consumers = 1
    kept_sums: tuple[str, ...] = ()
    """The sums the walk keeps in tensor memory across it, in its shapes' order (`accumulated`)."""
    staged_lefts = False
    """Whether a step's narrowed lefts (`Pᵀ`, `dSᵀ`) stage in shared memory as its kept products' left operand
    (`Tcgen05PairedKeys64`'s), not over its turn's tensor memory (`turn_of(..., narrowed=True)`)."""

    def step_layout(self) -> plgpu_core.SomeLayout:
        """The register layout a compute warpgroup reads its turn's scores and cotangents in: tensor memory's
        own, a row a thread."""
        return TMEM

    def step_part(self, block_q: int) -> int:
        """The queries a keys-first consumer reads of its turns at once (`attention_mosaic_dkv._placed_step`,
        its tile gradient's stage, its register model): a pass of dK alone half a `PART` (at `PART` a
        width-256 pair's, 16 query heads over 4, 12288 tokens in two documents, held 8 to 60 bytes past its
        consumers' 168 registers, which its walk of both at the same tiles fits), a walk staging its lefts
        its turn whole, in its collective layout (`Tcgen05PairedKeys64`), else `PART`."""
        alone = DK in self.kept_sums and DV not in self.kept_sums
        return block_q if self.staged_lefts else PART // 2 if alone else PART

    def write_left(self, into, value: jax.Array, *, first: int = 0) -> None:
        """A step's narrowed left (`Pᵀ` or `dSᵀ`) written `into` its turn's (`turn_of(..., narrowed=True)`)
        from its column `first`: over the turn's tensor memory (`write`)."""
        self.write(into, value, first=first)

    @property
    def walked_rows(self) -> int:
        # Its walked tile its kept products' depth, their right operands staged at the swizzle whose depth
        # group divides it (`walked_swizzles`): 32 16-bit rows at 64 bytes.
        return 32

    def product_scratch(self, consumers: int, widths: tuple[int, ...], lefts: tuple = (),
                        ahead: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                        together: tuple[int, ...] = (), tmem_limit: int | None = None) -> dict:
        # The program's two turns of the scores and of their cotangents (`ahead`'s widths, a step's walked
        # tile), a packed 16-bit view over each (`lefts`' dtype: the narrowed lefts over the turn's first
        # half), the kept sums (`sums`, `kept_sums`'), and the hand-offs: the scores' (`scored`, two turns,
        # the issuer's commit), the given lefts' (`formed`, two, the compute warpgroups' threads, their
        # tensor-memory stores ordered before the products that read them) and the walk's end (`finished`,
        # the issuer's last commit). A fused walk's (`widths`: its dQ's halves' columns) each step's dQ over
        # its turns, a half of its columns over each (a 64-row accumulator of them, half a column's lanes
        # each, `Tcgen05ChunksIssuer`'s), and its hand-offs: the issuer's commit (`dq_ready`) and the
        # compute warpgroup's read of it, its turns free (`freed`: over a pair, as `formed`, both CTAs'
        # reads at the leader's barrier, whose product warp alone issues into them).
        del consumers, together, tmem_limit
        ((scores, cotangents), (left,)) = ahead, tuple(dict.fromkeys(lefts))
        rows, (_, dtype) = self.rows, left

        def turns(width: int, halves: tuple[int, ...]):
            return tuple(plgpu.RefUnion(self.tensor_memory((rows, width)),
                                        self.tensor_memory((rows, 2 * width), dtype),
                                        *(self.dq_memory(scores, half) for half in halves))
                         for _ in range(TURNS))

        fused = {"dq_ready": self.signals(TURNS).scratch(), "freed": self._formed().scratch()}
        return {"scored": self.signals(TURNS).scratch(), "formed": self._formed().scratch(),
                "finished": self.signals(1).scratch(), **(fused if widths else {}),
                SCORES: turns(scores, widths[:1]), COTANGENTS: turns(cotangents, widths[1:2]),
                **{name: self.tensor_memory((rows, width))
                   for name, width in zip(self.kept_sums, sums, strict=True)}}

    def dq_memory(self, step: int, columns: int):
        """A fused walk's step's dQ accumulator of `columns` over a turn (`product_scratch`): a row of its
        `step` queries each (a 64-row accumulator, half a column's lanes each)."""
        return self.tensor_memory((step, columns))

    def dq_issued(self, given: Mapping, fused: mosaic.Product, turn: int, n) -> None:
        """A fused walk's step `n`'s dQ `= dS K` over turn `turn` (`issuing`): its left the score cotangents
        its compute warpgroup staged (`fused.left`'s turn), its right the resident keys (`fused.right`), a
        half of their columns over each of the turn's accumulators (`dq_of`)."""
        del n  # the step's turn holds its staging
        staged, keys = given[fused.left].at[turn].T, given[fused.right]
        for half, acc in enumerate(self.dq_of(turn)):
            columns = acc.shape[1]
            self.products(acc, staged, keys.at[:, pl.ds(half * columns, columns)], accumulate=False)

    def dq_layout(self, acc: Accumulator) -> plgpu_core.SomeLayout:
        """The register layout a compute warpgroup reads a fused walk's dQ accumulator `acc` in (`dq_read`):
        a 64-row accumulator's."""
        del acc
        return plgpu.Layout.WGMMA

    def _formed(self) -> Signals:
        """The given lefts' hand-off (`HandOffs.formed`): a compute warpgroup's arrival a turn, over a pair
        (`topology`) both CTAs' at the leader's barrier alone (`Signals.leader`), which the leader's product
        warp alone waits on (`issuing`)."""
        return dataclasses.replace(self.signals(TURNS), topology=self.topology, leader=self.topology.paired)

    def product_columns(self, products: tuple | None) -> int:
        # Its scratch's tensor memory as it allocates it (`product_scratch`): each turn's union the widest of
        # what it aliases, beside its kept sums.
        if products is None:
            return 0
        scratch = self.product_scratch(*products)
        held = (scratch[SCORES], scratch[COTANGENTS], *(scratch[name] for name in self.kept_sums))
        return resources.tensor_memory_columns(held)

    def product_shared(self, scratch) -> tuple:
        return tuple(scratch[name] for name in ("scored", "formed", "finished", "dq_ready", "freed")
                     if name in scratch)

    def _hand_offs(self) -> HandOffs:
        """The program's hand-offs (`product_scratch`'s, `HandOffs`)."""
        found = self._scoped()
        fused = {name: self.signals(TURNS).opened(found[name]) for name in ("dq_ready", "freed")
                 if name in found}
        turns = self.signals(TURNS)
        return HandOffs(turns.opened(found["scored"]), turns.opened(found["formed"]),
                        self.signals(1).opened(found["finished"]), **fused)

    def turn_of(self, name: str, turn: int, *, narrowed: bool = False) -> Accumulator:
        """Turn `turn`'s accumulator of `SCORES` or `COTANGENTS` (`product_scratch`'s), or its narrowed left
        over the turn's first half (`narrowed`, two 16-bit values to a column)."""
        wide, packed, *_ = self._scoped()[name][turn]
        columns = int(wide.shape[1])
        if not narrowed:
            return Accumulator(wide, (self.rows, columns))
        return Accumulator(column_span(packed, 0, columns), (self.rows, columns), dtype=packed.dtype)

    def dq_of(self, turn: int) -> tuple[Accumulator, ...]:
        """A fused walk's step's dQ over turn `turn`, its halves of columns in order (`product_scratch`'s,
        `DQ`): over the scores' turn, then the cotangents'."""
        return tuple(Accumulator(half, tuple(half.shape))
                     for name in (SCORES, COTANGENTS) for half in self._scoped()[name][turn][2:])

    def dq_read(self, slots) -> tuple[jax.Array, ...]:
        """A compute warpgroup's step's dQ (`dq_of` its turn's halves), read once the issuer's products of it
        are done (`dq_ready`), in registers in the layout a 64-row accumulator loads into; its turns freed
        for the issuer's next products into them (`freed`) once read."""
        dq_ready, freed = self._hand_offs().fused()
        dq_ready.wait(dq_ready.turn(slots.n))
        halves = tuple(self.read(acc, layout=self.dq_layout(acc)) for acc in self.dq_of(slots.turn))
        plgpu.wait_load_tmem()
        freed.published(freed.turn(slots.n))
        return halves

    def awaited(self, slots) -> tuple[Accumulator, Accumulator]:
        """A compute warpgroup's step's scores and their cotangents (its turn's), once the issuer's products
        of them are done (`scored` at the step's ordinal)."""
        scored = self._hand_offs().scored
        scored.wait(scored.turn(slots.n))
        return self.turn_of(SCORES, slots.turn), self.turn_of(COTANGENTS, slots.turn)

    def given(self, slots) -> None:
        """A compute warpgroup's step's lefts written over its turn (`turn_of(..., narrowed=True)`) given to
        the issuer, their stores visible to its products first."""
        formed = self._hand_offs().formed
        formed.published(formed.turn(slots.n))

    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[mosaic.Product] = (),
                reads_ahead: tuple[str, ...] = (), deferred: Sequence[str] = (),
                drain: Callable | None = None, repeats: int = 1) -> tuple[C, tuple]:
        # A compute warpgroup's steps of the walk's one segment, those whose ordinal is its own among the
        # `consumers` (its role `mosaic.ROLE`): a trip over `TURNS` in turn (each turn a constant: a traced
        # turn picks no allocation), each step at its ordinal (its signals' turn), past the walk's end not
        # taken (`rings.taken`), and marked (`mosaic.stepped`); then the issuer's last products awaited
        # (`finished`), whose sums the epilogue reads, zeros where the walk has no step. With `repeats`, the
        # segments' steps walked that many times in a loop, each pass's ordinals from where the last's left
        # (`PlacedSlots.repeat` its pass): one walk of their steps as the issuer and loader take them.
        if reads_ahead or deferred or drain is not None:
            raise NotImplementedError(f"{self.name} issues its products on a role: none read early or late")
        del streams, first, in_flight, unrolled, products
        segments = list(mosaic.stepped(segments))
        if not segments:
            raise ValueError("Tcgen05Walked.walk requires at least one segment")
        if len(segments) > 1 and self.consumers != TURNS:
            raise ValueError(f"Tcgen05Walked.walk takes several segments only with {TURNS} consumers, "
                             f"got {self.consumers}")
        own = mosaic.ROLE.get()
        lo, hi = segments[0][1], segments[-1][2]
        count = (hi - lo) * repeats
        def make_loop(step, seg_lo, seg_hi, repeat=0):
            shift = repeat * (hi - lo)

            def placed(trip, carry, accumulators):
                for turn in range(own, TURNS, self.consumers):
                    n = TURNS * trip + turn

                    def stepped(carry, n=n, turn=turn):
                        # No step's first is a constant here (the walk's trips are its compute warpgroups').
                        slots = PlacedSlots(n, turn, first=False, more=n + 1 < count, repeat=repeat)
                        return step(lo + n - shift, slots, carry, accumulators)[0]

                    if turn == own:
                        carry = stepped(carry)
                    else:
                        (carry,) = rings.taken(n < count, lambda held, stepped=stepped: (stepped(held),),
                                                carry)
                return carry, accumulators

            first_trip = lax.div(jnp.maximum(seg_lo + shift - lo - own, 0) + TURNS - 1, TURNS)
            end_trip = lax.div(jnp.maximum(seg_hi + shift - lo - own, 0) + TURNS - 1, TURNS)
            return rings.Loop(placed, first_trip, end_trip)

        def passed(repeat, carry, accumulators):
            loops = tuple(make_loop(step, seg_lo, seg_hi, repeat) for step, seg_lo, seg_hi in segments)
            return rings.looped(loops, carry, accumulators), accumulators

        loops = ((rings.Loop(passed, 0, repeats),) if repeats > 1
                 else tuple(make_loop(*segment) for segment in segments))
        carry, kept = self.accumulated(loops, start, shapes, interpret, initial)
        finished = self._hand_offs().finished
        finished.wait(finished.turn(0))
        if own == 0:
            # A block no step reads: its sums no product's, zeros (the first warpgroup's to store).
            pl.when(hi <= lo)(lambda: self.zeroed(kept))

        return carry, kept

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool,
                       initial: tuple | None = None) -> tuple[C, tuple]:
        # The kept sums in the program's tensor memory across the walk (`product_scratch`'s), the issuer's
        # products onto them, its first fresh (`issuing`); read past the walk a block of columns at a time
        # where stored (`walks.Kept`, `stored`).
        del interpret, initial
        found = self._scoped()
        sums = tuple(Accumulator(found[name], shape)
                     for name, shape in zip(self.kept_sums, shapes, strict=True))
        return rings.looped(segments, start, sums), tuple(walks.Kept(acc, layout=STORED) for acc in sums)

    def issuing(self, streams, products: Sequence[mosaic.Product], lo, hi, *, first,
                lefts: Sequence[Mapping], ready: Sequence, reaches: Sequence[tuple] | None = None,
                shares: Mapping | None = None, given_back: Sequence[str] = ()) -> None:
        # Once the resident tiles are in (`ready`, their barriers), the walk's steps as `issued` runs them: a
        # step's scores and their cotangents fresh into its turn, then the kept products onto their sums
        # (`WalkedProducts.kept`, in their declared order) once its compute warpgroup gives their lefts, but
        # at the walk's first step, whose sums are its products' alone; each stream's slot given back by
        # the commit of the step's last product that reads it (`CommittedRing`), a stream no product reads
        # (`given_back`: rows' statistics its compute warpgroups read before they give their lefts) by the
        # commit of the step's kept products, which follow its lefts; the walk's end committed
        # once its last are issued. A kept product reads its program's share of its right's columns
        # (`shares[into]`, `(first, count)`; the whole where it has none). A fused walk's dQ over the step's
        # turns once their compute warpgroup read the step before last's.
        # Its one compute warpgroup's tiles, its walk the program's.
        del reaches
        (given,) = lefts
        placed = walked_products(products, self.kept_sums)
        hand_offs = self._hand_offs()
        scored, formed, finished = hand_offs.scored, hand_offs.formed, hand_offs.finished
        held = self._scoped()
        sums = {name: Accumulator(held[name], tuple(held[name].shape)) for name in self.kept_sums}
        shares = {} if shares is None else shares
        last_reader = {product.right: index for index, product in enumerate((*placed.ahead, *placed.kept))}

        def shared(slot, product: mosaic.Product):
            first_column, count = shares.get(product.into, (0, None))
            return slot if count is None else slot.at[:, pl.ds(first_column, count)]

        def read(position: int, product: mosaic.Product, index):
            # The product's right's slot of the step, given back past the step's last product that reads it.
            ring = streams[product.right]
            turn = ring.turn(index - first)
            return ring.acquire(turn), lambda: (ring.release(turn) if last_reader[product.right] == position
                                                else None)

        def score(index, turn: int) -> None:
            if placed.fused is not None:
                _, freed = hand_offs.fused()
                pl.when(index - lo >= TURNS)(lambda: freed.wait(freed.turn(index - lo - TURNS)))
            released = []
            for position, product in enumerate(placed.ahead):
                slot, release = read(position, product, index)
                self.products(self.turn_of(product.into, turn), given[product.left],
                              slot.T if product.transposed else slot, accumulate=False)
                released.append(release)
            scored.committed(scored.turn(index - lo), self.topology)
            for release in released:
                release()

        def weigh(index, turn: int) -> None:
            n = index - lo
            formed.wait(formed.turn(n))
            for position, (product, left) in enumerate(zip(placed.kept, placed.given, strict=True),
                                                       len(placed.ahead)):
                slot, release = read(position, product, index)
                self.products(dataclasses.replace(sums[product.into], accumulate=n > 0),
                              self.turn_of(left, turn, narrowed=True), shared(slot, product))
                release()
            for name in given_back:
                streams[name].release(streams[name].turn(index - first))
            if placed.fused is not None:
                # dQ over the step's turns once their products are read (tcgen05's products from one thread
                # run in order), committed (`dq_ready`).
                self.dq_issued(given, placed.fused, turn, n)
                dq_ready, _ = hand_offs.fused()
                dq_ready.committed(dq_ready.turn(n), self.topology)

        for barrier in ready:
            plgpu.barrier_wait(barrier)
        rings.looped(issued(score, weigh, lo, hi), None, ())
        if placed.fused is not None:
            # The last turns' frees, which no step after them waits for: observed, so no phase of `freed`
            # completes unseen (the ring protocol's checker, tests/test_attention_placed.py).
            _, freed = hand_offs.fused()
            for back in range(TURNS, 0, -1):
                pl.when(hi - lo >= back)(lambda back=back: freed.wait(freed.turn(hi - lo - back)))
        finished.committed(finished.turn(0), self.topology)


def walked_launch(family: mosaic.Family) -> str:
    """The backward launch a walked placement is written for: keys first the dK/dV launch's (`"dkv"`),
    queries first the dQ launch's (`"dq"`); raises for any other family."""
    return "dkv" if walked(family).holds_keys else "dq"


def walked(family: mosaic.Family) -> "Tcgen05Walked":
    """`family` as a walk tcgen05 places (`Tcgen05Walked`), which a launch that places its products on a
    role is; raises for any other."""
    if not isinstance(family, Tcgen05Walked):
        raise TypeError(f"{family.name} places no backward walk on a role")
    return family


class Tcgen05KeysFirst(Tcgen05Walked):
    """tcgen05's keys first: the attention backward's dK/dV walk placed (`Tcgen05Walked`), a key a row,
    its steps a tile of queries each, its two compute warpgroups (`COMPUTE`) taking them in turn, dK and dV
    kept (keys first `Sᵀ = K Qᵀ` and `dPᵀ = V dOᵀ` ahead, dV `+= Pᵀ dO` and dK `+= dSᵀ Q`)."""

    name = "tcgen05.keys"
    consumers = COMPUTE
    holds_keys = True
    kept_sums = (DK, DV)



class Tcgen05PairedKeys(Tcgen05KeysFirst):
    """tcgen05's keys first over a pair of CTAs (`mosaic_sm100.PAIRED`, FlashAttention 4's 2-CTA backward on
    CUTLASS's 2-SM UMMA): each CTA a key block of its own as `Tcgen05KeysFirst` holds it, the pair's products
    over both's rows (`Sᵀ` and `dPᵀ` over the pair's keys, each CTA holding half of a step's queries and
    output cotangents; dV and dK onto both's sums, each CTA holding half of the queries' and cotangents'
    columns: `rings.Paired` views), issued by the leader's product warp alone (`issuing`) into both CTAs'
    tensor memory, allocated together (`Tcgen05Issuer.tensor_memory`), its commits arriving at both CTAs'
    barriers (`Topology.issued`). Each CTA's compute warpgroups read and give their own rows' turns, their
    given lefts arriving at the leader's barrier (`_formed`). A CTA's walk reads half the bytes of its step's
    queries and output cotangents, and its products half the shared memory of each right operand. Its
    resident keys and values each CTA's own block, copied partitioned (`loading`). A fused walk's dQ is a
    product over the pair too (a kernel's tcgen05 instructions take one `.cta_group`, PTX ISA), transposed
    (`dq_issued`: dQᵀ `= Kᵀ dSᵀ`, `PAIRED_DQ_WIDTH` rows), so a step's query tile stays the one CTA's."""

    name = "tcgen05.keys.pair"
    topology = PAIRED
    cluster = PAIRED.ctas
    pairs_product = True

    def dq_memory(self, step: int, columns: int):
        # dQᵀ over the pair (`dq_issued`): each CTA its half of `PAIRED_DQ_WIDTH` rows by the step's
        # `columns` queries, tcgen05's 2-CTA M=128 accumulator (`TMEMLayout.M64_COLLECTIVE_LAYOUT`).
        del step
        return self.tensor_memory((PAIRED_DQ_WIDTH // self.cluster, columns),
                                  layout=plgpu.TMEMLayout.M64_COLLECTIVE_LAYOUT(columns))

    def dq_layout(self, acc: Accumulator) -> plgpu_core.SomeLayout:
        return plgpu.Layout.TCGEN05_M64_COLLECTIVE(acc.shape[1])

    def dq_issued(self, given: Mapping, fused: mosaic.Product, turn: int, n) -> None:
        # dQᵀ `= Kᵀ dSᵀ` over the pair, a key block's product in turn onto its one accumulator (`dq_of`): its
        # left each CTA's half of the head's columns of both blocks' keys (`fused.left`, `PAIR_KEYS`), its
        # right each CTA's half of the step's queries of both blocks' score cotangents (`fused.right`,
        # `handoffs.PeerRef`: a CTA's own block's its own stores, the partner's its st.async), once both
        # CTAs' slots are whole (`get`, the leader's ready barrier, `exchanged`'s `filled`); the slot given
        # back on both CTAs by the commit past its products (`release`).
        keys, exchanged = given[fused.left], given[fused.right]
        step = exchanged.turn(n)
        slot = exchanged.get(step)
        (acc,) = self.dq_of(turn)
        for block in range(self.cluster):
            acc = self.products(acc, keys.at[block].T, slot.at[block], accumulate=block > 0)
        exchanged.release(step)

    def exchanged(self, slots, peers, parts: tuple) -> None:
        """A compute warpgroup's step's score cotangents exchanged for its fused dQᵀ (`dq_issued`'s right):
        `parts`, its key block's half of the step's queries a CTA's each, its own CTA's into its own slot and
        its peer's into its peer's, each at its own block (`handoffs.PeerRef.given`); then its own slot whole
        (its stores and its peer's st.async), its CTA's arrival at the leader's ready barrier (`filled`),
        which the leader's product warp awaits (`dq_issued`)."""
        cta, step = mosaic.cluster_index(self.cluster), peers.turn(slots.n)
        for at in range(self.cluster):
            pl.when(cta == at)(lambda at=at: peers.given(step, parts[at], parts[self.cluster - 1 - at],
                                                         at=(at,), peer_index=self.cluster - 1 - at))
        peers.filled(step)

    def issuing(self, streams, products: Sequence[mosaic.Product], lo, hi, *, first,
                lefts: Sequence[Mapping], ready: Sequence, reaches: Sequence[tuple] | None = None,
                shares: Mapping | None = None, given_back: Sequence[str] = ()) -> None:
        # The leader's product warp alone: every product, commit and slot release spans the pair.
        issue = functools.partial(super().issuing, streams, products, lo, hi, first=first, lefts=lefts,
                                  ready=ready, reaches=reaches, shares=shares, given_back=given_back)
        pl.when(self.topology.leads())(issue)

    def loading(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None
                ) -> Callable[[], None]:
        # Its resident blocks the pair's (`rings.Split`: the pair's keys, each CTA's block its own), each
        # CTA's copy partitioned and tracked by the leader's barrier, which the leader's product warp alone
        # awaits (`issuing`'s `ready`): no role here awaits them, the partner's barrier never completing.
        del axes
        copies = list(copies)
        if not all(isinstance(view, rings.Split) for view, _, _ in copies):
            raise ValueError(f"{self.name}'s resident blocks are the pair's (`rings.Split`), not {copies}")

        @pl.when(issued)
        def _():
            for view, ref, barrier in copies:
                plgpu.copy_gmem_to_smem(view.ref, ref, barrier, **self.topology.copied(view.along))

        return lambda: None


@dataclasses.dataclass(frozen=True)
class Tcgen05PairedKeys64(Tcgen05PairedKeys):
    """`Tcgen05PairedKeys` at 64 key rows a CTA, 128 a pair (FlashAttention 4's width-256 2-CTA backward):
    the pair's products tcgen05's 2-CTA M=128, each CTA's accumulators 64 rows in the collective layout
    (`TMEMLayout.M64_COLLECTIVE_LAYOUT`, its columns split over the lanes' halves), so a width-256 head's dK
    and dV beside two turns of `Sᵀ` and `dPᵀ` hold in tensor memory in one launch. Its accumulators take no
    view of their columns (`Accumulator.whole`): a compute warpgroup reads a turn whole in the collective
    register layout (`step_layout`, `step` its walked tile's queries), and stages its narrowed lefts in
    shared memory (`staged_lefts`, `STAGED`), its kept products' left operand there."""

    step: int = 64

    name = "tcgen05.keys.pair64"
    rows = 64
    role_rows = 64
    staged_lefts = True

    @property
    def walked_rows(self) -> int:
        # The collective layout's walked tile a multiple of 64 queries, its right operands' swizzle depth.
        return 64

    def specialized(self, rows: int, columns: int) -> "Tcgen05PairedKeys64":
        # Its collective register layout its walked tile's queries' (`backward_family`).
        del rows
        return self if columns == self.step else dataclasses.replace(self, step=columns)

    @property
    def layout(self) -> plgpu_core.SomeLayout:
        return plgpu.Layout.TCGEN05_M64_COLLECTIVE(self.step)

    @property
    def row(self):
        return self.layout.reduce(1)

    @property
    def column(self):
        return self.layout.reduce(0)

    @property
    def native_row(self):
        return self.row

    @property
    def native_column(self):
        return self.column

    def step_layout(self) -> plgpu_core.SomeLayout:
        return self.layout

    def iota(self, shape: tuple[int, ...], dimension: int) -> jax.Array:
        if len(shape) == 2:
            return plgpu.broadcasted_iota(jnp.int32, shape, dimension,
                                          layout=plgpu.Layout.TCGEN05_M64_COLLECTIVE(shape[1]))
        return super().iota(shape, dimension)

    def _collective(self, width: int):
        """A 64-row collective accumulator of `width` columns in tensor memory (`tensor_memory`)."""
        return self.tensor_memory((self.rows, width), layout=plgpu.TMEMLayout.M64_COLLECTIVE_LAYOUT(width))

    def product_scratch(self, consumers: int, widths: tuple[int, ...], lefts: tuple = (),
                        ahead: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                        together: tuple[int, ...] = (), tmem_limit: int | None = None) -> dict:
        # `Tcgen05Walked`'s, its turns and sums collective accumulators, its lefts each turn's shared-memory
        # operand (`STAGED`); no fused walk's dQ (`widths`), which its launch never takes.
        del consumers, together, tmem_limit
        if widths:
            raise ValueError(f"{self.name} stages its lefts: no fused walk's dQ over its turns")
        ((scores, cotangents), (left,)) = ahead, tuple(dict.fromkeys(lefts))
        (_, dtype) = left
        turns = {name: tuple(self._collective(width) for _ in range(TURNS))
                 for name, width in ((SCORES, scores), (COTANGENTS, cotangents))}
        staged = {STAGED[name]: tuple(operand((self.rows, width), dtype, width) for _ in range(TURNS))
                  for name, width in ((SCORES, scores), (COTANGENTS, cotangents))}
        return {"scored": self.signals(TURNS).scratch(), "formed": self._formed().scratch(),
                "finished": self.signals(1).scratch(), **turns, **staged,
                **{name: self._collective(width) for name, width in zip(self.kept_sums, sums, strict=True)}}

    def product_shared(self, scratch) -> tuple:
        return (*super().product_shared(scratch), *(ref for name in STAGED.values() for ref in scratch[name]))

    def turn_of(self, name: str, turn: int, *, narrowed: bool = False):
        # Its narrowed left the turn's shared-memory operand (`STAGED`), else the turn's collective
        # accumulator, read whole in its layout (`Accumulator.whole`).
        found = self._scoped()
        if narrowed:
            return found[STAGED[name]][turn]
        wide = found[name][turn]
        columns = int(wide.shape[1])
        return Accumulator(wide, (self.rows, columns), whole=plgpu.Layout.TCGEN05_M64_COLLECTIVE(columns))

    def write_left(self, into, value: jax.Array, *, first: int = 0) -> None:
        # The turn's shared-memory operand, whole (a turn read whole, `step_layout`).
        if first:
            raise ValueError(f"{self.name} stages a turn's left whole, not from column {first}")
        into[...] = value.astype(into.dtype)

    def given(self, slots) -> None:
        # Its reads of the turn's tensor memory done and its lefts' stores visible to the async proxy, which
        # the leader's products read them through, before its arrival (`Tcgen05Walked.given`).
        plgpu.wait_load_tmem()
        plgpu.commit_smem()
        super().given(slots)

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool,
                       initial: tuple | None = None) -> tuple[C, tuple]:
        # `Tcgen05Walked`'s, each kept sum read whole in its collective layout where stored (`Kept`'s layout).
        del interpret, initial
        found = self._scoped()
        sums = tuple(Accumulator(found[name], shape, whole=plgpu.Layout.TCGEN05_M64_COLLECTIVE(shape[1]))
                     for name, shape in zip(self.kept_sums, shapes, strict=True))
        kept = tuple(walks.Kept(acc, layout=acc.whole) for acc in sums)
        return rings.looped(segments, start, sums), kept

    def zeroed(self, kept: tuple) -> None:
        # A block no step reads: each sum's collective tensor memory zeros, whole.
        for sums in kept:
            plgpu.async_store_tmem(sums.acc.ref, plgpu.layout_cast(
                jnp.zeros(sums.acc.shape, jnp.float32), sums.acc.whole))
        plgpu.commit_tmem()


class Tcgen05QueriesFirst(Tcgen05Walked):
    """tcgen05's queries first: the attention backward's dQ walk placed (`Tcgen05Walked`), a query a row,
    each step a tile of keys, one compute warpgroup whose registers carry the rows' sums across the walk,
    dQ kept (`S = Q Kᵀ` and `dP = dO Vᵀ` ahead, dQ `+= dS K`): where a fused keys-first walk's resident keys
    and values and its query streams pass a block's shared memory (width 256)."""

    name = "tcgen05.queries"
    consumers = 1
    kept_sums = (DQ,)


KEYS = Tcgen05KeysFirst()
"""tcgen05's keys first: the attention backward's dK/dV walk on 128-row products a warp issues (row 4839)."""

PAIRED_KEYS = Tcgen05PairedKeys()
"""tcgen05's keys first over a pair of CTAs: the dK/dV walk's products spanning the pair (row 16564)."""

PAIRED_KEYS_64 = Tcgen05PairedKeys64()
"""tcgen05's keys first over a pair of CTAs at 64 key rows a CTA (`Tcgen05PairedKeys64`): a width-256 head's
dK/dV walk in one launch."""


class Tcgen05KeysPass(Tcgen05KeysFirst):
    """`Tcgen05KeysFirst`'s pass of dK alone in a dK/dV launch apart by output (`BackwardTiles.outputs`): its
    scores and their cotangents issued ahead, dK kept, its whole width in tensor memory beside its turns."""

    name = f"{Tcgen05KeysFirst.name}.keys"
    kept_sums = (DK,)


class Tcgen05ValuesPass(Tcgen05KeysFirst):
    """`Tcgen05KeysFirst`'s pass of dV alone (`Tcgen05KeysPass`'s other): its scores alone issued ahead (no
    `dPᵀ`, no score cotangents formed), dV kept."""

    name = f"{Tcgen05KeysFirst.name}.values"
    kept_sums = (DV,)


class Tcgen05PairedKeysPass(Tcgen05PairedKeys):
    """`Tcgen05PairedKeys`'s pass of dK alone (`Tcgen05KeysPass` over a pair of CTAs)."""

    name = f"{Tcgen05PairedKeys.name}.keys"
    kept_sums = (DK,)


class Tcgen05PairedValuesPass(Tcgen05PairedKeys):
    """`Tcgen05PairedKeys`'s pass of dV alone (`Tcgen05ValuesPass` over a pair of CTAs)."""

    name = f"{Tcgen05PairedKeys.name}.values"
    kept_sums = (DV,)


_BY_OUTPUT = {Tcgen05KeysFirst: (Tcgen05KeysPass(), Tcgen05ValuesPass()),
              Tcgen05PairedKeys: (Tcgen05PairedKeysPass(), Tcgen05PairedValuesPass())}
"""Each keys-first walk's passes by output, dK's then dV's: one walk a pass, as the family is one."""


def passes(family: mosaic.Family) -> bool:
    """Whether `family`'s keys-first walk takes passes by output (`by_output`): one CTA's or a pair's at 128
    key rows a CTA, not a walk holding both sums at once (`Tcgen05PairedKeys64`)."""
    return type(family) in _BY_OUTPUT


def by_output(family: mosaic.Family, *, keys: bool) -> Tcgen05KeysFirst:
    """`family`'s keys-first walk (`Tcgen05KeysFirst`, one CTA's or a pair's) as one pass of a dK/dV launch
    apart by output (`BackwardTiles.outputs`): dK's (`keys`) or dV's, its own class (its name and sums its
    class's, so it states, compares and turns as one), at `family`'s turns. Raises for any other family."""
    passes = _BY_OUTPUT.get(type(family))
    if passes is None:
        raise TypeError(f"{family.name} walks no keys first")
    turned = passes[0 if keys else 1].turned(family.turns)
    if not isinstance(turned, Tcgen05KeysFirst):
        raise ValueError(f"{family.name} takes {family.turns} turns, which no pass takes")
    return turned


def launch_walks(family: mosaic.Family, *, apart: bool) -> tuple[mosaic.Family, ...]:
    """The walks a dK/dV launch of `family` runs: its passes by output, dK's then dV's (`by_output`), where
    `apart` (`BackwardTiles.outputs`), else the one walk."""
    return (by_output(family, keys=True), by_output(family, keys=False)) if apart else (family,)

PAIRED_DQ_WIDTH = 128
"""The head width a fused pair's dQᵀ takes as its rows (`Tcgen05PairedKeys.dq_issued`): tcgen05's 2-CTA
M=128, each CTA's half 64, the least 2-CTA product (Mosaic GPU's `tcgen05.mma` takes M 64 or 128 a CTA)."""

PAIR_KEYS = "pair_keys"
"""A fused pair's dQᵀ left (`Tcgen05PairedKeys.dq_issued`): each CTA's half of the head's columns of both
key blocks of the pair, resident across the walk."""

EXCHANGED = "exchanged"
"""A fused pair's dQᵀ right (`Tcgen05PairedKeys.dq_issued`): the step's score cotangents of both key blocks,
each CTA's half of the step's queries, exchanged between the pair (`handoffs.PeerBuffers`)."""

QUERIES = Tcgen05QueriesFirst()
"""tcgen05's queries first: the attention backward's dQ walk on 128-row products a warp issues (row 4839)."""
