"""The attention template's Mosaic GPU dK/dV launch keys first (`attention_mosaic_backward`): each consumer's
key block resident, walked by the query tiles that read it, its dK and dV, and the hook's key and tile
gradients; the fused fast form's keys-first launch adds each tile's dQ too."""

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import launches, tuning
from dew.nn.kernels.templates import (
    across,
    attention_algebra as algebra,
    attention_gradient as gradient,
    band,
    mosaic,
    mosaic_sm100,
    outputs,
    placed,
    resources,
    rings,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import DKV_GRADS, TILED, Dropout, Kind, by_power, shared_place
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    TileWalk,
    _coords,
    _Spans,
    _streamed,
    _views_of,
    band_paired,
    column_share,
    head_first,
    head_layout,
    head_slice,
    head_unlayout,
    held_params,
    holders,
    issued_into,
    keys_first_sides,
    modelled,
    param_types,
    placed_scratch,
    reducing,
    riding,
    scheduled_roles,
    score_streams,
    score_views,
    split_queries,
    stages_after_walks,
    stated,
    transposed_swizzles,
    walk_held,
)
from dew.nn.kernels.templates.attention_mosaic_scores import (
    KEY_ROWS,
    PART,
    _Backward,
    _dq_added,
    _query_tile_loaded,
    _relay_tiles,
    _relayed,
    _score_cotangents,
    _score_params,
    _score_weights,
    _scores,
    _splits_scores,
    batch_head,
    k_working_bytes,
    launch_grid,
    walk_streams,
)
from dew.nn.kernels.templates.hooks import Side


def _dkv_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                     stages: int, columns: int = 1, tiled: bool = False,
                     params: tuple = ()) -> tuple[list, dict, list]:
    """The dK/dV program's allocations as `Family.scoped` takes them, in `_dkv_launch`'s order: its consumers'
    resident keys and values; dK's output stage and dV's (the one stage where the widths agree), fp32, each
    its program's share of the `columns`; each consumer's stage for its key gradients' sums; the two loads'
    barriers; a fused launch's (`BackwardTiles.fused`) staged score cotangents and dQ tile each consumer's;
    where its logits' queries are staged (`BackwardTiles.staged_logits`) one slot's of them and their two
    turns; where a score hook's tile parameter is `tiled`, each consumer's stage for its tile gradients'
    stores (`Family.stored`); each consumer's relay tile where its weights and score cotangents reach dV's
    and dK's products through shared memory (`Family.relay_shape`, `_relayed`); and its query and
    output-cotangent streams, and its logits' queries' unless staged, in `stages` slots (`Family.streams`). On
    a layout whose
    consumers feed their rings (`split_queries`) the consumers share one key block, held once, and each takes
    its share of a slot's queries: every block a product of theirs reads staged at the swizzle their share's
    contraction takes (`swizzling.swizzle_for`). The output and key gradients' stages, which no walk reads,
    are scoped after the walks where the family scopes them apart (`stages_after_walks`), in their slots. The
    score hook's parameters that ride the stream of queries (`params`, each its `Kind` and dtype:
    `score_streams`: a tile's keys-first block of the program's key block) take one each, staged plain."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    split = split_queries(family)
    # A family placing its products on a role keys first (`placed.KEYS`) holds one key block its compute
    # warpgroups walk in turn, each a whole slot of queries a step.
    holders, rows = ((1, block_q // consumers) if split else (1, block_q) if family.places_on_role
                     else (consumers, block_q))
    swizzle = swizzling.swizzle_for(dtype, rows, width, value_width) if split else None
    # Each holder's output stages, where it stores its own sums: the consumers sharing a key block store
    # theirs summed once, in a scope of their own after the walk's (`_summed_stored`).
    # A family placing its products on a role reads its sums out of tensor memory a stage's columns at a time
    # (`placed.Tcgen05Placed.stored`, CUTLASS's sub-tiled epilogue) so fused walks fit within shared memory.
    out_width, value_out = width // columns, value_width // columns
    if family.places_on_role:
        out_width = value_out = stores.staged_columns(out_width, (jnp.float32,))
    outputs = [] if split else [
        family.staged_memory((holders, max(block_q, block_k), out_width), jnp.float32),
        *([] if value_width == width
          else [family.staged_memory((holders, block_k, value_out), jnp.float32)]),
        *family.vector_stage((holders, block_k), jnp.float32)]
    after = outputs if stages_after_walks(family) else []
    scoped = [family.staged_memory((holders, block_k, width), dtype, swizzle),
              family.staged_memory((holders, block_k, value_width), dtype, swizzle),
              *([] if after else outputs), family.load_barriers(holders), family.load_barriers(holders)]
    blocks: dict[str, tuple] = {"queries": ((block_q, width), dtype),
                                "douts": ((block_q, value_width), dtype)}
    if config.fused:
        # A fused launch's (`_dkv_step`'s `add_dq`): each consumer's score cotangents staged for dQ's
        # product, their transpose its left operand, and its dQ tile's stage for the add; a placed walk's
        # a ring of `REDUCED` slots of half a stage's columns each, a barrier a slot for its fill (the
        # compute warpgroup's arrival) and one for its free (the reducer's), `_PlacedDq`.
        scoped.append(family.staged_memory((consumers, block_k, rows), dtype))
        if family.places_on_role:
            scoped += [family.staged_memory((consumers, REDUCED, rows, out_width // REDUCED), jnp.float32),
                       *(tuple(plgpu.Barrier(num_arrivals=1, num_barriers=REDUCED) for _ in range(consumers))
                         for _ in range(2))]
        else:
            scoped.append(family.staged_memory((consumers, rows, width), jnp.float32))
    if config.staged_logits:
        # One slot's queries taken by the power, which the first consumer stages for every consumer's share,
        # and the two turns that order its writes against their products' reads (`_staged_logits`): the
        # logits' product reads that stage transposed, at the swizzle a transposed read takes.
        staged = transposed_swizzles(config, "logits").get("logits", swizzle) if swizzle is None else swizzle
        scoped += [family.staged_memory((block_q, width), dtype, staged), family.schedule(consumers),
                   family.schedule(consumers)]
    else:
        blocks["logits"] = ((block_q, width), dtype)
    if tiled:
        query_first = _query_first_grad(family, tuple(kind for kind, _ in params))
        dims = (rows, block_k) if query_first else (block_k, rows)
        scoped.append(family.staged_memory((consumers, *dims), jnp.float32))
    scoped += _relay_tiles(family, consumers, block_k, rows, dtype)
    # Keys first, the logits' and dP's products read their queries (the stream of them by the power where it
    # has one, its stage where staged) and the output cotangents transposed; a launch's own swizzle every
    # stream's.
    transposed = transposed_swizzles(config, *(("logits",) if "logits" in blocks else ()), "douts")
    swizzles = transposed if swizzle is None else dict.fromkeys(blocks, swizzle)
    # A tile parameter's blocks of one key block's, the one holder a launch streaming them takes
    # (`MosaicBackward.legal`).
    hooked = score_streams(family, params, "queries", block_k, block_q)
    swizzles = {**swizzles, **dict.fromkeys(hooked, swizzling.UNSWIZZLED),
                **(placed.walked_swizzles(KEYS_FIRST, dtype, block_q) if family.places_on_role else {})}
    streams = walk_streams(family, blocks, hooked, stages, consumers, swizzles, KEYS_FIRST)
    return scoped, streams, after


def _dkv_step(walk: _Backward, resident: tuple, rows_of, coords_of, params_of, store_tiles, shares, part,
              logits_stage, add_dq, index, slots, carry, accumulators, *, masked: bool = True):
    """A dK/dV consumer's query tile `index`, its keys the tile's rows (`[bk, bq]`, FlashAttention 3's order,
    hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp's SdP_swapAB): its scores `K Qᵀ` (the call's power taken after
    the product) and score cotangents from the query and output cotangent slots (`slots`) and its resident
    keys and values (`resident`), under the tile's queries' statistics (`rows_of(first query)`, in a column's
    layout), its coordinates (`coords_of(first query)`) and its hook parameters (`params_of(first query,
    like, slots=slots)`, those riding the queries' stream the slots'). The weights and the score cotangents,
    their keys as their rows, are dV's and dK's left operands from the registers (`algebra.value_weights`,
    `cotangent_product`'s `aᵀ @ b`), issued into `accumulators` in place. The key gradients' sums (`carry`)
    take the pulled cotangents' row sums, and the tile gradients go to `store_tiles(first query, pieces)`,
    `[bk, bq]` each. The consumer takes `part` of each slot's queries (`(first, count)`, `split_queries`; the
    whole slot where its keys are its own)."""
    k_smem, v_smem = resident
    family, tiles, kinds = walk.program.family, walk.program.tiles, walk.kinds
    first_row, count = part
    shape = (tiles.block_k, count)
    dk_acc, dv_acc = accumulators
    q_slot, do_slot = slots["queries"], slots["douts"]
    if logits_stage is not None:
        logits_slot = _staged_logits(walk, logits_stage, q_slot, part)
    else:
        logits_slot = slots["logits"]
        logits_slot = logits_slot if count == tiles.block_q else logits_slot.at[pl.ds(first_row, count)]
    if count != tiles.block_q:
        q_slot, do_slot = q_slot.at[pl.ds(first_row, count)], do_slot.at[pl.ds(first_row, count)]
    q_first = index * tiles.block_q + first_row
    # The logits from the queries taken by the call's power, matching the forward's `(Q 2^p) Kᵀ` bit for bit
    # without overflowing fp32 or underflowing bf16 keys: either its own stream, or staged per step from the
    # call's queries (`BackwardTiles.staged_logits`). dK uses the unscaled queries.
    read = walk.places_read(masked=masked)
    fused = add_dq is not None
    coords = coords_of(q_first, shape=shape, read=read)
    rows = rows_of(q_first, count)
    dtypes = (do_slot.dtype, q_slot.dtype)
    if _splits_scores(walk):
        def between(s):
            if logits_stage is not None:
                walk.program.family.turn(logits_stage[2], walk.consumers, wait=False)
            _, weights, slopes, seen = _score_weights(walk, coords, (), s, rows[0], rows[1], masked=masked)
            return weights, slopes, seen

        # S and dP issued together, S's weights made as dP runs on (`Issuer.summed_together`'s `then`).
        (weights, slopes, seen), dp = (read() for read in family.summed_together(
            (shape, shape), (lambda acc: family.products(acc, k_smem, logits_slot.transpose((1, 0))),
                             lambda acc: family.products(acc, v_smem, do_slot.transpose((1, 0)))),
            then=(between, None)))
        cotangents = _score_cotangents(coords, weights, dp, rows[2], rows[3], seen)
        scored = (weights, weights, cotangents, slopes, seen)
    else:
        s, dp = (read() for read in family.summed_together(
            (shape, shape), (lambda acc: family.products(acc, k_smem, logits_slot.transpose((1, 0))),
                             lambda acc: family.products(acc, v_smem, do_slot.transpose((1, 0))))))
        if logits_stage is not None:
            # Staged queries read (products waited): next step's stage may be written.
            walk.program.family.turn(logits_stage[2], walk.consumers, wait=False)
        # Keeping masked/unmasked walks separate avoids holding both branches' tiles and stats live together.
        scored = _scores(walk, coords, params_of(q_first, s, slots=slots), s, dp, *rows, masked=masked)
    narrowed, logits, pieces = _weighed(walk, coords, scored, dtypes, one_part=fused)
    (q0, q_share), (v0, v_share) = shares
    q_columns, do_columns = q_slot.at[:, pl.ds(q0, q_share)], do_slot.at[:, pl.ds(v0, v_share)]
    dv_acc = issued_into(family, dv_acc, narrowed if isinstance(narrowed, tuple) else (narrowed,), do_columns,
                         walk.interpret)
    if not fused:
        # Each part formed as its product is issued (`algebra.formed_parts`).
        parts = algebra.formed_parts(logits * walk.grad_scale, q_slot.dtype, accurate=walk.accurate,
                                     rows=True)
        dk_acc = issued_into(family, dk_acc, parts, q_columns, walk.interpret)
    else:
        # The fused launch's (the fast form's one part, `_weighed`'s): dK's left operand from the registers,
        # and staged, its transpose dQ's (`algebra.cotangent_product`'s `a @ b`), the tile's dQ added into
        # dQ, the query tile's other key blocks adding theirs; a consumer's share of a
        # 128-query slot is 64 rows, warpgroup MMA's least (`MosaicBackward.legal`).
        dk_acc = issued_into(family, dk_acc, (logits,), q_columns, walk.interpret)
        add_dq(logits, q_first)
    if shares[0][0] == 0:
        store_tiles(q_first, [(kind, piece) for kind, piece in zip(kinds, pieces, strict=True)
                              if kind in TILED])
        key_pieces = [piece for kind, piece in zip(kinds, pieces, strict=True) if kind == Kind.KEY]
        carry = tuple(total + piece for total, piece in zip(carry, key_pieces, strict=True))
    return carry, (dk_acc, dv_acc)

def dq_halves(width: int) -> tuple[int, ...]:
    """A fused keys-first walk's dQ's columns as its turns hold them (`placed.DQ`): a 64-row accumulator of
    at most 128 columns over each turn of a step, in their order (width 256 over both)."""
    return tuple(min(128, width - first) for first in range(0, width, 128))


FUSED_DQ = (mosaic.Product("keys", placed.DQ, "staged"),)
"""A fused keys-first walk's dQ product (`placed.WalkedProducts.fused`): `dS K` each step, its left the
step's score cotangents its compute warpgroup stages, its right the resident keys (`_PlacedDq`)."""

KEYS_FIRST = (mosaic.Product("logits", placed.SCORES, "keys", transposed=True, ahead=True),
              mosaic.Product("douts", placed.COTANGENTS, "values", transposed=True, ahead=True),
              mosaic.Product("douts", placed.DV, placed.SCORES, accumulate=True),
              mosaic.Product("queries", placed.DK, placed.COTANGENTS, accumulate=True))
"""A keys-first walk's products as a family placing them on a role issues them (`placed.walked_products`,
FlashAttention 4's backward): its scores `Sᵀ = K Qᵀ` from the queries taken by the call's power and their
cotangents `dPᵀ = V dOᵀ`, a step ahead, and dV's and dK's onto their sums, their lefts the weights and score
cotangents the step's compute warpgroup writes over the scores' and cotangents' turns (`_placed_step`)."""


def _placed_step(walk: _Backward, rows_of, coords_of, dq_added, index, slots, carry, accumulators, *,
                 masked: bool = True):
    """A compute warpgroup's query tile `index` of a walk whose family places its products on a role keys
    first (`placed.KEYS`, `KEYS_FIRST`): the tile's scores and their cotangents its issuer's (`awaited`, a key
    a thread's row in tensor memory's own layout), `PART` queries at a time under their statistics
    (`rows_of(first query, count)`) and coordinates (`coords_of`), the algebra's weights and pulled score
    cotangents (`_weighed`) written narrowed over the part's own columns of the turn (FlashAttention 4's `P`
    over `S`, a part's 16-bit values over its first half, read already), then given to the issuer for dV's
    and dK's products (`given`). The plain call's alone: no hook's parameters, dropout or tile gradients
    (`MosaicBackward._keys_first_legal`). A fused walk's (`dq_added`, `_PlacedDq`) stages its score
    cotangents for its step's dQ product too, and adds that dQ into the call's once the issuer's is done."""
    family, tiles = placed.walked(walk.program.family), walk.program.tiles
    q_first = index * tiles.block_q
    scores, cotangents = family.awaited(slots)
    weights = family.turn_of(placed.SCORES, slots.turn, narrowed=True)
    pulled = family.turn_of(placed.COTANGENTS, slots.turn, narrowed=True)
    read = walk.places_read(masked=masked)
    for first in range(0, tiles.block_q, PART):
        s = family.read(scores, first=first, columns=PART, layout=mosaic_sm100.TMEM)
        dp = family.read(cotangents, first=first, columns=PART, layout=mosaic_sm100.TMEM)
        coords = coords_of(q_first + first, shape=(tiles.block_k, PART), read=read)
        scored = _scores(walk, coords, (), s, dp, *rows_of(q_first + first, PART), masked=masked)
        (narrowed,), logits, _ = _weighed(walk, coords, scored, (weights.dtype, pulled.dtype), one_part=False)
        family.write(weights, mosaic.unscaled_part(narrowed), first=first)
        (cotangent,) = algebra.formed_parts(logits * walk.grad_scale, pulled.dtype, accurate=False, rows=True)
        family.write(pulled, mosaic.unscaled_part(cotangent), first=first)
    if dq_added is not None:
        # Stage score cotangents from tensor memory in swizzled layout (`mosaic_sm100.STORED`), since
        # Mosaic GPU layout inference rejects direct stores from tensor-memory row layout.
        plgpu.commit_tmem()
        dq_added.staged(slots.turn)[...] = family.read(pulled, layout=mosaic_sm100.STORED)
        plgpu.commit_smem()
    family.given(slots)
    if dq_added is not None:
        dq_added.added(family.dq_read(slots), q_first, slots)
    return carry, accumulators


REDUCED = 2
"""The slots of each compute warpgroup's ring of a placed fused walk's dQ (`_PlacedDq`): it writes one while
the reducer's add reads the other (`stores.OUTPUT_BUFFERS`'s two), each half the one stage's columns it
replaces, so the launch's shared memory is unchanged."""


@dataclasses.dataclass(frozen=True)
class _PlacedDq:
    """A fused keys-first walk's dQ (`_placed_step`'s `dq_added`): each compute warpgroup's stage of its
    step's score cotangents (`staged(turn)`, `[bk, bq]`) and its ring of `REDUCED` dQ slots, which it fills
    a slot's columns of its step's dQ at a time (`added`) and the launch's reducer adds into the call's at
    the step's query tile (`reduced`, `handoffs.REDUCER`), each slot's fill and its free a barrier's phase
    (the ring's `filled`, the warpgroup's arrival, and `emptied`, the reducer's, once its add has read the
    slot), so compute warpgroups do not stall waiting on their own add reads before writing the next chunk."""

    walk: _Backward
    dq_ref: Any
    stages: tuple
    place: tuple

    def staged(self, turn: int):
        return self.stages[0].at[turn]

    def pieces(self) -> tuple[tuple[int, int], ...]:
        """A step's dQ a slot's columns at a time, in turn, each its first column and its count: its halves'
        (`dq_halves`), sliced by `stores.column_spans` (one chunk plan shared with `added`)."""
        columns, found, first = self.stages[1].shape[-1], [], 0
        for half in dq_halves(self.dq_ref.shape[-1]):
            found += [(first + at, count) for at, count in stores.column_spans(half, columns)]
            first += half
        return tuple(found)

    def _turn(self, ordinal, piece: int):
        """Piece `piece` of a compute warpgroup's `ordinal`-th step's turn of its ring."""
        return rings.Turn.of(ordinal * len(self.pieces()) + piece, REDUCED)

    def _view(self, q_first, turn: int = 0):
        row, head = self.place
        return self.dq_ref.at[turn, row, pl.ds(q_first, self.walk.program.tiles.block_q), head]

    def added(self, halves: tuple, q_first, slots) -> None:
        """A compute warpgroup's step's dQ `halves` (`slots`' turn its role, its ordinal among its steps the
        walk's over the turns) written into its ring a slot at a time, each slot once the reducer's add has
        read its last fill (`emptied`), its writes fenced for the add's read and the fill published
        (`filled`); interpreted, added into its own copy of the call's (`Family.added`, no reducer)."""
        family, stage = self.walk.program.family, self.stages[1]
        filled, emptied = self.stages[2][slots.turn], self.stages[3][slots.turn]
        if self.walk.interpret:
            first = 0
            for half in halves:
                columns = half.shape[1]
                family.added(half, self._view(q_first, slots.turn).at[:, pl.ds(first, columns)],
                             interpret=True, smem=stage.at[slots.turn, 0])
                first += columns
            return
        ordinal = slots.n // placed.TURNS
        written = [piece for half in halves for _, piece in stores.column_chunks(half, stage.shape[-1])]
        for index, piece in enumerate(written):
            turn = self._turn(ordinal, index)
            before = rings.Turn.of(turn.counter - REDUCED, REDUCED)
            pl.when(turn.counter >= REDUCED)(lambda before=before, slot=turn.slot: plgpu.barrier_wait(
                emptied.at[slot], phase=before.rotation))
            stage.at[slots.turn, turn.slot][...] = piece
            plgpu.commit_smem()
            plgpu.barrier_arrive(filled.at[turn.slot])

    def _steps(self, lo, hi, role: int):
        return lax.div(jnp.maximum(hi - lo - role, 0) + placed.TURNS - 1, placed.TURNS)

    def reduced(self, lo, hi, role: int) -> None:
        """A compute warpgroup's (`role`'s) reducer: the adds of its steps among the walk's `lo` to `hi` (step
        `n` the warpgroup's of its turn, `placed.TURNS`), each piece once filled (`filled`), each slot freed
        once the add after it is issued and its own read done (`emptied`), two adds reading at once; its last
        freed and its adds done before the program ends. A reducer a role: one serving both took each
        role's whole step in turn, the other's filling waiting on it. Interpreted, nothing (`added`)."""
        if self.walk.interpret:
            return
        stage, filled, emptied = self.stages[1], self.stages[2][role], self.stages[3][role]
        block_q, pieces = self.walk.program.tiles.block_q, self.pieces()

        def freed(last) -> None:
            # The add before the one just issued read: its slot free (the walk's first has none before it).
            pl.when(last >= 0)(lambda: plgpu.barrier_arrive(emptied.at[last]))

        def step(ordinal, last):
            # Mark the reducer's step index per turn (`mosaic.step_index`) so emission counts each reducer's
            # trips accurately rather than as a single program-level trip; turns use the raw ordinal.
            marked = ordinal
            for _ in range(placed.TURNS):
                marked = mosaic.step_index(marked)
            view = self._view((lo + role + placed.TURNS * marked) * block_q)
            for index, (first, columns) in enumerate(pieces):
                turn = self._turn(ordinal, index)
                plgpu.barrier_wait(filled.at[turn.slot], phase=turn.rotation)
                plgpu.copy_smem_to_gmem(stage.at[role, turn.slot], view.at[:, pl.ds(first, columns)],
                                        reduction_op="add")
                plgpu.wait_smem_to_gmem(1, wait_read_only=True)
                freed(last)
                last = jnp.asarray(turn.slot, jnp.int32)
            return last

        last = lax.fori_loop(0, self._steps(lo, hi, role), step, jnp.int32(-1))
        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        freed(last)
        plgpu.wait_smem_to_gmem(0)

    def drained(self, lo, hi, role: int) -> None:
        """A compute warpgroup's (`role`'s) last `REDUCED` fills of its ring read by the reducer's adds
        (`emptied`), its walk's steps `lo` to `hi` the walk's in turn: no slot's free left unobserved, and
        no scope after the walk written over a slot an add still reads."""
        if self.walk.interpret:
            return
        rings.drained((self.stages[3][role],), self._steps(lo, hi, role) * len(self.pieces()), REDUCED)


def _weighed(walk: _Backward, coords: algebra.Coords, scored: tuple, dtypes: tuple, *,
             one_part: bool) -> tuple:
    """A keys-first tile's: its weights narrowed for dV in the output cotangents' dtype
    (`algebra.value_weights`, the dropped ones, `algebra.drawn`; the dQ program's sums take them
    undropped), its pulled score cotangents and its hook's pieces (`gradient.pulled`), from its `_scores`
    5-tuple `scored`; the cotangents the fast form's one part in the queries' dtype where the launch takes
    it from the registers (`one_part`, the fused launch's), narrowed as they are formed."""
    values, queries = dtypes
    exponentials, weights, cotangents, slopes, seen = scored
    logits, pieces = gradient.pulled(cotangents, slopes, seen, walk.kinds, KEY_ROWS)
    if one_part:
        parts = algebra.cotangent_parts(logits * walk.grad_scale, queries, accurate=False)
        logits = mosaic.unscaled_part(*parts)
    multiplier = algebra.drawn(coords, coords.q_pos, coords.k_pos)
    if multiplier is not None:
        exponentials, weights = exponentials * multiplier, weights * multiplier
    if one_part:
        # The fused launch stages them for dV's product (bf16 alone, `MosaicBackward.legal`).
        return algebra.value_weights(exponentials, weights, values, multiplier is not None), logits, pieces
    return algebra.value_parts(weights, values), logits, pieces


def _staged_logits(walk: _Backward, stage: tuple, q_slot, part: tuple):
    """A step's logits' queries, the slot `q_slot`'s taken by the call's power, staged in `stage` (its ref,
    its written and read turns, the consumer's index): the first consumer stages the whole slot (a share of
    32 of its 64 rows takes no warpgroup-MMA tile to load and store), once every consumer has read the last
    step's (`read`, which each arrives at past its product and once before its walk, and waits for once
    past it), and every consumer waits for it (`written`); the consumer's share of it, `part`'s rows."""
    ref, written, read, index = stage
    family, consumers = walk.program.family, walk.consumers
    family.turn(read, consumers, arrive=False)

    @pl.when(index == 0)
    def _():
        family.staged(by_power(family.tile_of(q_slot), walk.spec.prescale), ref)

    family.turn(written, consumers)
    first, count = part
    return ref if count == ref.shape[0] else ref.at[pl.ds(first, count)]

def _query_first_grad(family, kinds) -> bool:
    # TILE and BAND share one output stage. Keep its keys-first geometry when a band also writes it.
    return family.copies_tiled_rows and Kind.TILE in kinds and Kind.BAND not in kinds


def _tiles_stored(family: mosaic.Family, refs, stage, place: tuple, k_first, index, first, pieces, *,
                  query_first: bool) -> None:
    """Store each `[bk, rows]` gradient tile once, at its program's keys and live query rows. A TPU
    dense side with a query-major bank transposes the tile into its single VMEM stage. Bands are stored
    keys-first at their queries' band-relative column. Unvisited entries retain the bank's zeros: a
    sole writer stores rather than adds (an A100 red.add.f32 flushed subnormal entries)."""
    row, head = place
    tiles, bands = refs
    tiles, bands = iter(tiles), iter(bands)
    for kind, piece in pieces:
        assert stage is not None
        rows = pl.ds(first, piece.shape[1])
        if kind is Kind.TILE:
            keys = pl.ds(k_first, piece.shape[0])
            ref = next(tiles)
            if query_first:
                family.stored((piece.T,), (ref.at[row, head, rows, keys],), smem=stage.at[index])
            else:
                family.stored((piece,), (ref.at[row, head, keys, rows],), smem=stage.at[index])
            continue
        ref, origins = next(bands)
        origin_row, _ = shared_place(origins.shape, row, 0)
        origin = family.scalar_of(origins.at[origin_row, 0, pl.ds(first, 1)])
        column, inside = band.band_column(origin, k_first, piece.shape[0], ref.shape[-2])

        @pl.when(inside)
        def _(ref=ref, piece=piece, column=column, rows=rows):
            view = ref.at[row, head, pl.ds(column, piece.shape[0]), rows]
            family.stored((piece,), (view,), smem=stage.at[index])


def _dkv_stored(family: mosaic.Family, sums: tuple, views: tuple, stages: tuple, *, index) -> None:
    """A dK/dV consumer's dK and dV of its own keys to their `views`, and its key gradients' sums written to
    theirs, the program's row's and head's (one writer each: an A100's `red.add.f32` into their zeros flushed
    a subnormal sum), through its `stages` (dK's output stage, dV's, the key gradients')."""
    out_smem, dv_smem, rows_smem = stages
    dk, dv, *key_sums = sums
    dk_view, dv_view, *key_views = views
    dk_stage = out_smem.at[index, pl.ds(0, dk.shape[0])]
    if dv_smem is out_smem:
        family.stored((dk, dv), (dk_view, dv_view), smem=dk_stage)
    else:
        family.stored((dk,), (dk_view,), smem=dk_stage)
        family.stored((dv,), (dv_view,), smem=dv_smem.at[index])
    rows_stage = None if rows_smem is None else rows_smem.at[index]
    for key_sum, key_view in zip(key_sums, key_views, strict=True):
        # Each key gradient, the walk's row sums, written to its row's and head's `[B, H, Kp]`.
        family.stored((family.as_row(key_sum),), (key_view,), smem=rows_stage)


def _graded(kinds: tuple, shares: tuple, shape: tuple, keys_padded: int, params: tuple, *, query_first: bool
            ) -> tuple[list[Kind], list[tuple], tuple[tuple[int, ...], ...]]:
    """Hook gradient kinds written by `shares` (`DKV_GRADS`; empty for later column shares), their per-head
    buffer shapes (preserving each row's scale for `template.hook_gradient`), and equal-shape groups
    (`stacked.groups`) for queries of `shape` `[B, Q, H, D]`."""
    graded = [kind for kind in kinds if kind in DKV_GRADS] if shares[0][0] == 0 else []
    columns = iter(param.shape[-1] for param, kind in zip(params, kinds, strict=True)
                   if kind is Kind.BAND and graded)
    tile = (shape[1], keys_padded) if query_first else (keys_padded, shape[1])
    buffers = [(shape[0], shape[2], keys_padded) if kind == Kind.KEY
               else (shape[0], shape[2], next(columns), shape[1]) if kind is Kind.BAND
               else (shape[0], shape[2], *tile) for kind in graded]
    return graded, buffers, stacked.groups(buffers)


def _dkv_refs(refs, treedef, leaves: int, graded: list[Kind], groups: tuple, *, widths: bool, split: bool,
              fused: bool, after: bool, vectors: bool) -> tuple:
    """Unpack the dK/dV program's refs by role: inputs, unflattened spans/params, `(dq, dk, dv)` outputs,
    scoped allocations (`k_smem, v_smem, dk_stage, dv_stage, rows_stage, *rest`), and grouped hook grads."""
    inputs, refs = refs[:9], refs[9:]
    unflattened, refs = treedef.unflatten(refs[:leaves]), refs[leaves:]
    dq_ref, refs = (refs[0], refs[1:]) if fused else (None, refs)
    grad_refs, refs = refs[:len(groups)], refs[len(groups):]
    views = stacked.views(grad_refs, groups)
    dk_ref, dv_ref, *refs = refs
    keyed = tuple([ref for ref, kind in zip(views, graded, strict=True) if kind == wanted]
                  for wanted in DKV_GRADS)
    keys, values, rest = refs[0], refs[1], refs[2:]
    if split or after:
        held = (keys, values, None, None, None, *rest)
    else:
        count = (1 if widths else 2) + vectors
        held = (keys, values, *_output_stages(rest[:count], widths=widths, vectors=vectors), *rest[count:])
    return inputs, unflattened, (dq_ref, dk_ref, dv_ref), held, keyed

def _shared_views(family: mosaic.Family, outputs, grad_refs, graded: list[Kind], block_k: int, *,
                  heads: int, grid: tuple[int, ...], grid_names: tuple[str, ...]) -> tuple:
    """dK's and dV's views (`outputs`, the dK/dV launch's) and each key gradient's (`grad_refs`, the program's
    row's and head's, `_graded`) at the program's key block, the one its consumers share
    (`split_queries`)."""
    dk_ref, dv_ref = outputs
    row, head = batch_head(family, heads, grid, grid_names)
    keys = pl.ds(family.program_index("k_tiles") * block_k, block_k)
    key_views = [ref.at[row, head, keys]
                 for ref, kind in zip(grad_refs, graded, strict=True) if kind == Kind.KEY]
    return dk_ref.at[row, keys, head], dv_ref.at[row, keys, head], *key_views

def _summed_allocations(family: mosaic.Family, shape: tuple[int, ...], consumers: int) -> tuple:
    """The output stage and cross-consumer reduction scratch (`across.summing`) scoped for one summed
    output in `_summed_stored`, shared with resource planning (`_dkv_summed_allocations`)."""
    return family.staged_memory(shape, jnp.float32), across.summing(shape, consumers)


def _dkv_summed_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, *,
                            columns: int = 1, key_grads: int = 0) -> tuple:
    """Each post-walk scope opened by `_summed_stored` when `split_queries(family)` holds: one per output
    (`dK`, `dV`, and any `Kind.KEY` gradient), sharing `_summed_allocations` with emission."""
    if not split_queries(family):
        return ()
    block_k = config.block_k
    shapes = [(block_k, width // columns), (block_k, value_width // columns),
              *((block_k,) for _ in range(key_grads))]
    return tuple(_summed_allocations(family, shape, config.consumers) for shape in shapes)


def _dkv_sibling_scope(scope: resources.Scope, siblings: tuple) -> resources.Scope:
    """Budget post-walk `_summed_stored` scopes as sibling maxima of `scope`'s whole walk allocation."""
    if not siblings:
        return scope
    return dataclasses.replace(scope, program=(), walks=((scope.program, *scope.walks), *siblings))


def _summed_stored(family: mosaic.Family, sums: tuple, views: tuple, consumers: int) -> None:
    """The sums of the `consumers` sharing a key block (each over its share of the queries) added in a fixed
    order and stored once to their `views` (`across.summed_across`), dK's and dV's and the key gradients'
    (the program's row's and head's, one writer each), each in a
    scope after the walk's, whose shared memory it reuses (`across.summing`): wait for the walk's pending
    tile-gradient stores to finish reading their stage before reusing shared memory."""
    family.store_wait(0)
    for place, (value, view) in enumerate(zip(sums, views, strict=True)):
        def written(summed, stage, view=view, place=place):
            family.stored((summed if place < 2 else family.as_row(summed),), (view,), smem=stage)

        def total(stage, value=value, written=written, **scratch):
            across.summed_across(value, scratch, lax.axis_index("wg"), consumers,
                                 lambda summed: written(summed, stage))

        stage, scratch = _summed_allocations(family, value.shape, consumers)
        swizzling.run_scoped(total, stage, **scratch, collective_axes="wg")


def _output_stages(refs, *, widths: bool, vectors: bool) -> tuple:
    """dK's output stage, dV's (dK's where the head `widths` agree) and the key gradients' from the first of
    `refs` (`_dkv_allocations`' outputs)."""
    dk_stage = refs[0]
    dv_stage = refs[0] if widths else refs[1]
    rows_stage = refs[1 if widths else 2] if vectors else None
    return dk_stage, dv_stage, rows_stage
def _keys_last(arrays, kinds, *, transpose_kinds=TILED) -> tuple[jax.Array, ...]:
    """Swap the two matrix axes for entries physically stored keys first."""
    return tuple(jnp.swapaxes(array, -1, -2) if kind in transpose_kinds else array
                 for array, kind in zip(arrays, kinds, strict=True))

def _dkv_kernel(walk: _Backward, entry, query, key, value, dout, shares: tuple, name: str, *,
                grid: tuple[int, int, int], grid_names: tuple[str, str, str], group_dkv: bool = False):
    """The dK/dV program `entry`'s launch (`Family.kernel`) over `query` `[B, Qp, H, D]` and `key` and
    `value` `[B, Kp, Hk, D]`: dK and dV `[B, Kp, Hk, D]` when `group_dkv` sums query heads in-kernel, else
    `[B, Kp, H, D]` fp32 out, each its share's columns (`shares`), the hook's key and tile gradients added
    into refs of their own (`_dkv_launched`), and a fused walk's dQ; a program a key block a consumer, or one
    its consumers share (`holders`)."""
    batch, queries, heads, width = query.shape
    keys_padded, kv_heads, value_width = key.shape[1], key.shape[2], value.shape[-1]
    family, consumers, tiles = walk.program.family, walk.consumers, walk.program.tiles
    rows, keys = outputs.axis(query, 0), outputs.axis(key, 1)
    heads_of = outputs.axis(key, 2) if group_dkv else outputs.axis(query, 2)
    dkv_shape = (rows, heads_of, keys) if head_first(family, jnp.float32) else (rows, keys, heads_of)
    dk, dv = (outputs.output(jnp.float32, *dkv_shape, column_share(array, share))
              for array, (_, share) in zip((key, value), shares, strict=True))
    base_cost = stated(walk.spec, batch, heads,
                       tile_walk=TileWalk((queries, keys_padded), (tiles.block_q, tiles.block_k),
                                          holders(family, consumers), keyed=True,
                                          common=family.feeds_itself or tiles.staged_logits))
    launch_cost = (dataclasses.replace(base_cost, longest=base_cost.longest * (heads // kv_heads))
                   if group_dkv and base_cost is not None and base_cost.longest is not None else base_cost)
    return family.kernel(
        entry, out_type=(dk, dv),
        grid=grid,
        grid_names=grid_names, consumers=consumers, interpret=walk.interpret,
        approx_math=walk.approx_math,
        name=name,
        reducing_warpgroups=reducing(family, consumers, walk.reduces),
        registers=walk.registers(dq=False),
        # Its walk's statement, its work and bytes its emission's (`stated`); a grouped GQA launch walks
        # `heads // kv_heads` query heads serially per program (`longest`), keeping per-head total `steps`.
        cost=launch_cost,
        model_flops=modelled(walk.spec, batch, heads, walk.spec.queries or queries,
                             (width if walk.fused else 0) + shares[0][1] + shares[1][1]
                             + (value_width if shares[0][0] == 0 else 0)))

def _dkv_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                score_params: tuple, drop: Dropout | None, scaled: jax.Array, *, walk: _Backward
                ) -> tuple[jax.Array, ...]:
    """`_dkv_columns`' launch of each of the config's `columns`, its share of dK's and dV's columns (the
    score hook's key and tile gradients the first's), dK and dV joined along their widths; `scaled` the
    queries taken by the call's power, its logits' (`_dkv_step`)."""
    columns = walk.program.tiles.columns
    width, value_width = query.shape[-1] // columns, value.shape[-1] // columns
    name = "attention_dkv_fused" if walk.fused else "attention_dkv"
    launched: list[tuple[jax.Array, ...]] = [
        _dkv_columns(query, key, value, dout, peak, total, anchor, delta, key_index, spans, score_params,
                     drop, scaled, walk=walk,
                     shares=((column * width, width), (column * value_width, value_width)),
                     name=name + ("" if columns == 1 else f"_columns{column}"))
        for column in range(columns)]
    if columns == 1:
        return launched[0]
    dk, dv = (jnp.concatenate([out[place] for out in launched], axis=-1) for place in (0, 1))
    return dk, dv, *launched[0][2:]

def _keys_stored(family: mosaic.Family, sums: tuple, views: tuple, stages: tuple, after: Callable | None, *,
                 index, widths: bool) -> None:
    """A consumer's dK, dV and key gradients `sums` stored to their `views` (`_dkv_stored`) through the
    program's `stages`, or through those a scope `after` the walks holds (`stages_after_walks`, dK's and dV's
    one where the head `widths` agree, `_output_stages`)."""
    stored = functools.partial(_dkv_stored, family, sums, views, index=index)
    if after is None:
        stored(stages)
    else:
        after(lambda *scoped: stored(_output_stages(scoped, widths=widths, vectors=family.stages_vectors)))


def _stat_rows(family: mosaic.Family, stat_refs, row, head):
    """Per-query-tile row-statistic loader bound to `(row, head)` for `attention_dkv`."""
    return lambda q_first, rows: tuple(
        functools.partial(family.columns_of, ref.at[row, head, pl.ds(q_first, rows)]) for ref in stat_refs)


def _group_dkv_walk(walk: _Backward, streams, named: dict, score_refs, stat_refs, *, row, kv_head,
                    heads: int, group: int, k_first, lo, hi, run, part, stage, shares: tuple,
                    query_first: bool, relay, refs: tuple) -> tuple[jax.Array, jax.Array]:
    """Walk all `group` query heads sharing `kv_head` into one scoped `(dK, dV)` VMEM pair, ordering
    segments outside query heads so `emission` groups walks by segment."""
    family, program = walk.program.family, walk.program
    block_k = program.tiles.block_k
    shapes = tuple((block_k, share) for _, share in shares)
    group_walks = []
    for g in range(group):
        head_g = kv_head * group + g
        _, streams_g = _query_streams(family, streams, named, (score_refs, walk.kinds), row, head_g,
                                      heads=heads)
        step_g = _consumer_step(
            _relayed(walk, relay, 0), (row, head_g), k_first, 0, 0, part, stage, shares,
            query_first=query_first, refs=refs, statistics=_stat_rows(family, stat_refs, row, head_g))
        group_walks.append((streams_g, program.segmented(step_g, run, lo, hi)))

    def accumulate(dk_home, dv_home):
        dk_home[...] = jnp.zeros(dk_home.shape, dk_home.dtype)
        dv_home[...] = jnp.zeros(dv_home.shape, dv_home.dtype)
        for seg_idx in range(len(group_walks[0][1])):
            for streams_g, segs in group_walks:
                walk_held(family, streams_g, (segs[seg_idx],), (), shapes, walk.interpret,
                          initial=(dk_home[...], dv_home[...]), held=(dk_home, dv_home))
        return dk_home[...], dv_home[...]

    return swizzling.run_scoped(accumulate, *(family.staged_memory(shape, jnp.float32) for shape in shapes))


@tuning.lowered_once(("walk", "shares", "name"))
def _dkv_columns(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                 score_params: tuple, drop: Dropout | None, scaled: jax.Array, *, walk: _Backward,
                 shares: tuple, name: str) -> tuple[jax.Array, ...]:
    """Keys-first dK/dV launch over column `shares`: each consumer holds its `block_k` keys resident and
    walks reading query tiles (`_dkv_step`), returning fp32 dK/dV (`[B, Kp, Hk, D]` when GQA heads sum
    in-kernel on TPU, else `[B, Kp, H, D]`) plus key/tile hook gradients in `DKV_GRADS` order."""
    _, queries, heads, width = query.shape
    kv_heads, value_width = key.shape[2], value.shape[-1]
    program, consumers, kinds, family = walk.program, walk.consumers, walk.kinds, walk.program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    split, placing = split_queries(family), family.places_on_role
    pair, count = holders(family, consumers) * block_k, block_q // consumers if split else block_q
    q_steps, stages = queries // block_q, min(program.tiles.stages, queries // block_q)
    query_first = _query_first_grad(family, kinds)
    graded, buffers, groups = _graded(kinds, shares, query.shape, key.shape[1], score_params,
                                      query_first=query_first)
    group = heads // kv_heads
    # Call-wide `kinds` (not share-local `graded`) so multi-column shares agree on output head rank.
    group_dkv = (group > 1 and not family.budgets_registers and not walk.fused and Kind.KEY not in kinds)
    scaled_in = None if program.tiles.staged_logits else head_layout(family, scaled)
    stored = _keys_last(score_params, kinds, transpose_kinds=keys_first_sides(family))
    leaves, treedef = jax.tree.flatten((spans, stored, drop, scaled_in))
    tiled = any(kind in TILED for kind in graded)
    working = k_working_bytes(queries, width, value_width, query.dtype, dout.dtype, fused=walk.fused)
    grid, grid_names = launch_grid(family, kv_heads if group_dkv else heads, query.shape[0],
                                   key.shape[1] // pair, "k_tiles", causal=walk.spec.form == "causal",
                                   working_bytes=working)
    def body(*refs, streams, after=None):
        inputs, unflattened, outputs, held, (key_refs, tile_refs, band_refs) = _dkv_refs(
            refs, treedef, len(leaves), graded, groups, widths=value_width == width, split=split,
            fused=walk.fused, after=after is not None, vectors=family.stages_vectors)
        spans_of, score_refs, drop_of, l_ref = unflattened
        band_origins = [origins for origins, kind in zip(band_paired(score_refs, kinds), kinds, strict=True)
                        if kind is Kind.BAND]
        banded = tuple(zip(band_refs, band_origins, strict=True)) if band_refs else ()
        dq_ref, dk_ref, dv_ref = outputs
        q_ref, k_ref, v_ref, do_ref, *stat_refs = inputs
        k_smem, v_smem, out_smem, dv_smem, rows_smem, k_loaded, v_loaded, *rest = held
        relay, tile_stage, fused_stages, logits_stages = _held_stages(
            rest, relayed=bool(family.relay_shape(block_k, count)), tiled=tiled,
            fused=(4 if placing else 2) if walk.fused else 0)
        row, head = batch_head(family, heads, grid, grid_names)
        named = {"queries": q_ref, "douts": do_ref, **({} if l_ref is None else {"logits": l_ref})}
        views, streams_opened = ({}, streams) if group_dkv else _query_streams(
            family, streams, named, (score_refs, kinds), row, head, heads=heads)
        pair_first = family.program_index("k_tiles") * pair
        streamed = _streamed([program.readers(pair_first + index * block_k, q_steps, spans_of, row)[:2]
                              for index in range(holders(family, consumers))])
        ring = _PlacedDq(walk, dq_ref, tuple(fused_stages), (row, head)) if placing and walk.fused else None
        def consumer(index):
            holder = 0 if split or placing else index
            k_first = pair_first + holder * block_k
            kv_head = head if group_dkv else lax.div(head, group)
            _query_tile_loaded(family, (k_ref, v_ref), (k_smem, v_smem), (k_loaded, v_loaded),
                               (row, kv_head), k_first, holder,
                               issued=index == 0 if split or placing else True)
            lo, hi = (streamed if program.tiles.staged_logits
                      else program.readers(k_first, q_steps, spans_of, row)[:2])
            part = (index * count, count) if split else (0, block_q)
            stage = (*logits_stages, index) if logits_stages else None
            if stage is not None:
                family.turn(stage[2], consumers, wait=False)
            run = program.whole_run(k_first, q_steps, spans_of)
            step_refs = ((tile_refs, banded), tile_stage, spans_of, drop_of, score_refs,
                         k_smem, v_smem, dq_ref, fused_stages)
            if group_dkv:
                dk, dv = _group_dkv_walk(
                    walk, streams, named, score_refs, stat_refs, row=row, kv_head=kv_head, heads=heads,
                    group=group, k_first=k_first, lo=lo, hi=hi, run=run, part=part, stage=stage,
                    shares=shares, query_first=query_first, relay=relay, refs=step_refs)
                key_sums: tuple = ()
            else:
                step = _consumer_step(_relayed(walk, relay, index), (row, head), k_first, index, holder, part,
                                      stage, shares, query_first=query_first, refs=step_refs,
                                      statistics=_stat_rows(family, stat_refs, row, head))
                key_sums, (dk, dv) = family.walk_own(
                    streams_opened, views, (lo, hi), streamed, index,
                    lambda streams, lo, hi, counted: walk_held(
                        family, streams, program.segmented(step, run, lo, hi),
                        tuple(family.zeros((block_k,)) for _ in key_refs),
                        tuple((block_k, share) for _, share in shares), walk.interpret, first=counted))
            if ring is not None:
                ring.drained(lo, hi, index)
            if stage is not None:
                family.turn(stage[2], consumers, arrive=False)
            if split or (placing and index):
                return (dk, dv, *key_sums) if split else None
            span = pl.ds(k_first, block_k)
            outs = tuple(ref.at[head_slice(family, row, head, span, ref.dtype, width=val.shape[1])]
                         for ref, val in ((dk_ref, dk), (dv_ref, dv)))
            _keys_stored(family, (dk, dv, *key_sums), (*outs, *(ref.at[row, head, span] for ref in key_refs)),
                         (out_smem, dv_smem, rows_smem), after, index=index, widths=value_width == width)
            return None
        reached = functools.partial(program.readers, pair_first, q_steps, spans_of, row)
        return scheduled_roles(family, consumers, consumer, functools.partial(
            family.stream, streams_opened, views, *streamed), functools.partial(
            _keys_first_issued, walk, streams_opened, reached, first=streamed[0],
            resident=(k_smem, v_smem, k_loaded, v_loaded), staged=fused_stages, shares=shares),
            reducer=None if ring is None else lambda role: ring.reduced(*reached()[:2], role))

    scoped, rings, after = _dkv_allocations(family, program.tiles, width, value_width, query.dtype,
                                            stages=stages, columns=program.tiles.columns, tiled=tiled,
                                            params=param_types(map(Side, score_params, kinds)))
    products = placed_scratch(family, block_q, query.dtype, dq_halves(width) if walk.fused else (),
                              tuple(share for _, share in shares))
    def entry(*refs):
        summed = family.scoped(functools.partial(body, *refs), *scoped, streams=rings,
                               after_walks=tuple(after), **products)
        if summed is not None:
            first = 9 + len(leaves) + walk.fused
            grads = stacked.views(refs[first:first + len(groups)], groups)
            outputs = refs[first + len(groups):first + len(groups) + 2]
            _summed_stored(family, summed, _shared_views(family, outputs, grads, graded, block_k, heads=heads,
                                                         grid=grid, grid_names=grid_names), consumers)
    launch = _dkv_kernel(walk, entry, query, key, value, dout, shares, name, grid=grid,
                         grid_names=grid_names, group_dkv=group_dkv)
    return _dkv_launched(walk, launch, (query, key, value, dout, peak, total, anchor, delta, key_index,
                                        *leaves), graded, buffers, groups,
                         dq_shape=(query.shape[0], queries, heads, width), query_first=query_first,
                         dkv_heads=kv_heads if group_dkv else heads)

def _held_stages(rest: list, *, relayed: bool, tiled: bool, fused: int) -> tuple:
    """A dK/dV program's stages past its resident blocks and output stages, as `_dkv_allocations` lays them:
    its consumers' relay tiles where `relayed` and its tile gradients' stage where `tiled` (the last), a
    fused launch's `fused` stages and barriers (its placed walk's dQ ring, `_PlacedDq`), then its logits'."""
    relay, rest = (rest[-1:], rest[:-1]) if relayed else ([], rest)
    tile_stage, rest = (rest[-1], rest[:-1]) if tiled else (None, rest)
    return relay, tile_stage, rest[:fused], rest[fused:]


def _keys_first_issued(walk: _Backward, streams, reached: Callable, walked: placed.Tcgen05Walked, *, first,
                       resident: tuple, staged, shares: tuple) -> None:
    """A walk's issuer where it is placed keys first (`placed.Tcgen05Walked.issuing`): its products
    (`KEYS_FIRST`, a fused walk's dQ too, `FUSED_DQ`) over the key block's readers (`reached()`'s first
    two, formed in the issuer's role), a step ahead of the compute warpgroups that read them, its resident
    keys and values (`resident`, their tiles and their loads' barriers) their lefts once in, a fused walk's
    `staged` score cotangents, dK's and dV's `shares` of their columns."""
    k_smem, v_smem, k_loaded, v_loaded = resident
    lefts = {"keys": k_smem.at[0], "values": v_smem.at[0], **({"staged": staged[0]} if walk.fused else {})}
    walked.issuing(streams, KEYS_FIRST + (FUSED_DQ if walk.fused else ()), *reached()[:2], first=first,
                   lefts=(lefts,), ready=(k_loaded.at[0], v_loaded.at[0]),
                   shares={placed.DK: shares[0], placed.DV: shares[1]})


def _query_streams(family: mosaic.Family, streams, named: dict, score: tuple, row, head, *,
                   heads: int) -> tuple[dict, dict]:
    """A dK/dV program's views of its query streams (`named`'s refs, `_views_of`) beside those of its score
    hook's parameters that ride them (`score`, their refs and kinds: `score_views`, at the program's key
    tile), and its streams opened with them."""
    refs, kinds = score
    views = _views_of(family, named, row, head, heads=heads)
    if riding(family, kinds, "queries"):
        views |= score_views(family, refs, kinds, "queries", row, head, family.program_index("k_tiles"))
    return views, family.opened(streams, views)


def _consumer_step(walk: _Backward, place: tuple, k_first, index: int, holder: int, part: tuple, stage,
                   shares: tuple, *, refs: tuple, statistics, query_first: bool) -> Callable:
    """A dK/dV consumer's step over the keys from `k_first` (`_dkv_step`, or `_placed_step` when products
    are placed on a role), binding coordinates, hook parameters, tile gradient stores, resident K/V, and
    fused dQ adds."""
    tile_refs, tile_stage, spans_of, drop_of, score_refs, k_smem, v_smem, dq_ref, fused_stages = refs
    family = walk.program.family
    row, head = place
    if family.places_on_role:
        coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first, keys_first=True,
                                      draw=None)
        added = _PlacedDq(walk, dq_ref, tuple(fused_stages), place) if walk.fused else None
        return functools.partial(_placed_step, walk, statistics, coords_of, added)
    store_tiles = functools.partial(_tiles_stored, family, tile_refs, tile_stage, place, k_first, index,
                                    query_first=query_first)
    coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first, keys_first=True,
                                  draw=None if drop_of is None else drop_of.draw(row, head))
    # The key block's parameters held across the walk, read once (`held_params`), each query tile's of the
    # queries' stream its step's, the consumer's queries of the slot (`_score_params`).
    block_k = walk.program.tiles.block_k
    params_of = functools.partial(
        _score_params, family, score_refs, walk.kinds, row, head, k_first=k_first, keys_first=True,
        held=held_params(family, score_refs, walk.kinds, row, head, k_first, block_k, along="queries"),
        streamed=riding(family, walk.kinds, "queries"), at=(0, part[0]))
    def _adds(part, q_first):
        staged, out_stage = fused_stages
        family.staged(part, staged.at[index])
        held = k_smem.at[holder]
        _dq_added(walk, dq_ref, out_stage, place, index, q_first,
                  family.product(staged.at[index].transpose((1, 0)), held,
                                 (part.shape[1], held.shape[-1])))

    return functools.partial(_dkv_step, walk, (k_smem.at[holder], v_smem.at[holder]), statistics, coords_of,
                             params_of, store_tiles, shares, part, stage, _adds if walk.fused else None)


def _dkv_launched(walk: _Backward, launch, operands: tuple, graded: list[Kind], buffers: list,
                  groups: tuple, *, dq_shape: tuple[int, int, int, int], query_first: bool,
                  dkv_heads: int) -> tuple[jax.Array, ...]:
    """The dK/dV launch `launch` over `operands`: dK, dV and the hook's key and tile gradients in kind order,
    each into zeros at the call's batch rows and heads (`buffers`, `_graded`) whatever rows its
    parameter shares. A tile is stored by the program that reads its place, without a cross-head sum; the
    shared rows are summed after, each at its own scale (`template.hook_gradient`), rather than summing
    entries at different `value_shift` powers of two in the kernel; a fused one's dQ is added into zeros
    first, one copy or each consumer's own interpreted (`Family.added`). Gradients of one shape (`groups`)
    share one stacked ref (`stacked.zeros`)."""
    family = walk.program.family
    operands = (*(head_layout(family, arr) for arr in operands[:4]), *operands[4:])
    grads = stacked.zeros(buffers, groups, *operands[:4])
    if not walk.fused:
        dk, dv = launch(*operands, *grads)
        sides = stacked.read(grads, groups)
        if not query_first:
            sides = _keys_last(sides, graded)
        return head_unlayout(family, dk, dkv_heads), head_unlayout(family, dv, dkv_heads), *sides
    batch, queries, heads, width = dq_shape
    copies = walk.consumers if walk.interpret else 1
    dq_axes = head_slice(family, batch, heads, queries, jnp.float32)
    dq = jax.new_ref(launches.filled((copies, *dq_axes, width), jnp.float32, *operands[:4]))
    dk, dv = launch(*operands, dq, *grads)
    return (head_unlayout(family, stacked.added(dq), heads),
            head_unlayout(family, dk, dkv_heads), head_unlayout(family, dv, dkv_heads))
