"""What the attention template's Mosaic GPU backward launches share (`attention_mosaic_backward`): a launch's
static choices (`_Backward`), and a step's hook parameters and its weights and score cotangents under the
forward's statistics (`_scores`)."""

import dataclasses
import functools
import weakref
from collections.abc import Callable, Hashable
from types import MappingProxyType

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.extend import core as jax_core

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_gradient as gradient,
    mosaic,
    placed,
)
from dew.nn.kernels.templates.attention import DQ_GRADS, Draw, Kind, by_power
from dew.nn.kernels.templates.attention_backward_algebra import (
    derived_cotangents,
    derived_from_weights,
    derived_weights,
)
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    _param,
    _Program,
    _streamed,
    _views_of,
    bundle,
    head_slice,
    indexed_views,
    params_read,
    riding,
    score_stream,
    score_views,
    tile_lifetimes,
    tile_values,
)
from dew.nn.kernels.templates.attention_mosaic_registers import BackwardRegisters
from dew.nn.precision import scalar_power2

KEY_ROWS = MappingProxyType({Kind.KEY: lambda entries: entries.sum(axis=-1)})
"""`gradient.pulled`'s sums of a dK/dV tile, its keys its rows (`_dkv_step`): a key's over its row; the dK/dV
program writes no head's or query's gradient (`DKV_GRADS`)."""

PART = 16
"""The walked-axis slice a compute warpgroup of a placed backward walk takes of a step at once
(`attention_mosaic_dq._placed_dq_step`, `attention_mosaic_dkv._placed_step`): 32 registers per thread beside
the row's statistics."""


def walk_streams(family: mosaic.Family, blocks: dict, hooked: dict, stages: int, consumers: int,
                 swizzles: dict, products: tuple) -> dict:
    """Open `blocks` and `hooked` streams at `stages` slots, holding streams read only by ahead products
    (`placed.ahead_alone`) in one slot on `places_on_role` families."""
    once = ({name: blocks.pop(name) for name in placed.ahead_alone(products)}
            if family.places_on_role else {})
    streams = family.streams({**blocks, **hooked}, stages, consumers, swizzles=swizzles)
    if once:
        streams = {**streams, **family.streams(once, 1, consumers, swizzles=swizzles)}
    return streams


def uses_anchor_key(family: mosaic.Family, dropped: bool) -> bool:
    """Fast backwards that subtract the selected key's exact self-difference."""
    return dropped or family.copies_tiled_rows


@dataclasses.dataclass(frozen=True)
class _Backward:
    """A backward launch's static choices: its program's geometry, its forward's (`spec`: the call's form, the
    logits' scale and units, its score hook and initial state), its form, its consumers, whether it is
    interpreted, the score hook's parameter kinds (`kinds`), and whether the dK/dV program adds each tile's
    dQ too (`fused`: the fast form's one launch, dQ by atomic adds, D the forward's anchored one
    unrefined)."""

    program: _Program[BackwardTiles]
    spec: algebra.Forward
    accurate: bool
    consumers: int
    interpret: bool
    fused: bool
    kinds: tuple[Kind, ...]
    approx_math: bool
    """Whether its launches take the hardware's approximate transcendentals (`approximate`): never in the
    accurate form."""
    hooked: tuple[bool, bool]
    """Whether its score hook reads its queries' places and its keys' (`score_places`)."""
    dropped: bool
    """Whether the call drops entries (a `Dropout`)."""
    reduces: bool
    """Whether its score hook may reduce across warps (`hook_reduces`), its launches' warpgroups reserving
    their scratch (`reducing`)."""
    rounded: bool = True
    """Whether its caller takes dK and dV rounded to the operands' dtypes (`MosaicBackward.rounded`); where
    not, the fused launch stores them fp32 (`attention_mosaic_fused.stores_typed`)."""
    registered: BackwardRegisters | None = None
    """The call's facts its launches' registers read (`BackwardRegisters`), none where None."""
    query_only: bool = False
    """No score-side gradients or keys-first walk read the query launch's output rows."""
    overlapped: bool = True
    """Whether its step may overlap S's weights with dP's product (`_splits_scores`): disabled when consumers
    share dQ (`attention_mosaic_fused.DqShare`) because keeping S, dP, and weights live beside the shared
    exchange increases register pressure."""
    inverted: bool = False
    """Whether query-walked launches receive precomputed row statistics (`peak` already safe in the fast form
    and `total` already inverted as `1 / where(total == 0, 1, total)`), hoisted out of the inner tile loop."""
    prescaled_queries: bool = False
    """Whether a fast-form fused launch receives queries already taken by `spec.prescale` (`by_power`), so
    its steps read them straight from shared memory without in-loop register prescaling and `walked_sums`
    restores dK once by `1 / spec.prescale`."""

    def registers(self, *, dq: bool) -> int | None:
        """A consumer's registers in its launch at its program's tiles, the dQ launch's (`dq`) or a dK/dV
        one's, as its derivation counts them (`BackwardRegisters.at`), which the launch states with its
        kernel (`Family.kernel`'s `registers`); None where it states none, or its family budgets none
        (`Family.budgets_registers`)."""
        if self.registered is None or not self.program.family.budgets_registers:
            return None
        return self.registered.at(self.program.tiles, dq=dq)

    def places_read(self, *, masked: bool | None = None) -> tuple[bool, bool]:
        """Whether a step surely reads its queries' places and its keys' (`algebra.places_read`), `masked` or
        not, or either (None: chosen at run time, or every entry's visibility read)."""
        return algebra.places_read(self.spec, masked=masked is not False, hooked=self.hooked,
                                   dropped=self.dropped,
                                   padded=self.spec.keys % self.program.tiles.block_k != 0)

    @property
    def how(self) -> algebra.Recompute:
        """How the backward recomputes the forward's weights."""
        return algebra.recompute(self.spec)

    @property
    def scale(self) -> float:
        """The logits' scale."""
        return self.spec.scale

    @property
    def grad_scale(self) -> float:
        """The scale the gradients' cotangents take: the call's whole scale, the logits' times the power its
        query took before its products (`algebra.Forward.prescale`), against the call's own keys for dQ and
        its own queries for dK, so their products stay within the call's own range."""
        return self.spec.scale * self.spec.prescale

    @property
    def scaled(self) -> bool:
        """Whether the call's queries take a power of two inside the kernel for their logits (`by_power`):
        in registers where the fused launch did not receive `prescaled_queries`, or the keys-first launch's
        own stream or stage (`_dkv_step`)."""
        return self.spec.prescale != 1.0 and not self.prescaled_queries

    @property
    def summed(self) -> tuple[bool, ...]:
        """Which score parameters the dQ program sums per query (`DQ_GRADS`); the others' gradients the dK/dV
        program writes."""
        return tuple(not self.query_only and kind in DQ_GRADS for kind in self.kinds)

def _relay_tiles(family: mosaic.Family, consumers: int, rows: int, depth: int, dtype) -> list:
    """A backward launch's relay tiles, one a consumer, where its register left operands of `rows` x `depth`
    (its score cotangents and weights, a step's accumulators) cross warps on their way to a product's layout
    (`Family.relay_shape`: a family arranged by fewer rows than a role's, `bundle_of`); none elsewhere."""
    shape = family.relay_shape(rows, depth)
    return [family.staged_memory((consumers, *shape), dtype, family.relay_swizzle)] if shape else []


def _relayed(walk: _Backward, relay: list, index) -> _Backward:
    """`walk` whose family relays its register left operands through consumer `index`'s tile of `relay`
    (`_relay_tiles`' allocation, `Family.relaying`); itself where the launch allocates none."""
    if not relay:
        return walk
    family = walk.program.family.relaying(relay[0].at[index])
    return dataclasses.replace(walk, program=dataclasses.replace(walk.program, family=family))


def _score_params(family: mosaic.Family, refs, kinds: tuple[Kind, ...], row, head, first, like,
                  k_first=None, *, keys_first: bool = False, held: tuple | None = None, slots=None,
                  streamed: tuple[int, ...] = (), at: tuple = (0, 0)) -> tuple:
    """A tile's score hook parameters (`_param`), one per kind of `kinds`: those its walk holds its `held`
    values (`held_params`), those riding its stream (`streamed`, by index: `riding`) the step's `slots`'
    from `at`, every other read from its ref."""
    held = (None,) * len(kinds) if held is None else held
    return params_read(refs, kinds, lambda index, ref, kind, origins: _param(
        family, ref, kind, row, head, first, like, k_first, keys_first=keys_first, held=held[index],
        slot=slots[score_stream(index)] if slots is not None and index in streamed else None, at=at,
        origins=origins))

def _read(value):
    """Resolve a deferred reader (`functools.partial`), or return an eager value unchanged."""
    return value() if isinstance(value, functools.partial) else value


def _splits_scores(walk: _Backward) -> bool:
    """Whether a backward tile's scores split into `_score_weights` (`summed_together`'s `then` of `S`) and
    `_score_cotangents`: undropped fast-form walks without score-hook parameters on overlapping
    shared-memory issuers (keeping synchronous issuers on `_scores`)."""
    family = walk.program.family
    return (walk.overlapped and family.products_overlap and not family.operands_in_registers
            and not walk.interpret and not walk.accurate and not walk.dropped and not walk.kinds)


def _tile_scores(walk: _Backward, slots: tuple, resident: tuple, rows: tuple,
                 coords: algebra.Coords | functools.partial[algebra.Coords], whole,
                 shape: tuple[int, int], *, masked: bool | None, whole_operands: bool = False,
                 on_weights: Callable | None = None, after_weights: Callable | None = None
                 ) -> tuple[jax.Array, jax.Array]:
    """A queries-first step's tile of a fast-form call whose score hook, if any, takes no parameters
    (`_fused_step`'s, `_coop_step`'s): its `S` and `dP` products (issued together, `summed_together`,
    overlapping `_score_weights` with `dP` where `_splits_scores` and `masked is not None`), masked where
    `masked`, or where it is None chosen at run time, unmasked where every query sees the tile `whole`. When
    `on_weights` and `after_weights` are supplied on an overlapped step, stages narrowed `P` during `dP` and
    issues `dV` before computing `dS`. Returns its weights narrowed for dV (`algebra.value_weights`), a
    dropping call's dropped (`algebra.drawn`), and its score cotangents through the hook (`gradient.pulled`),
    one part in the operands' dtype (dK's and dQ's); with `whole_operands` (fp16's, `algebra.running_parts`),
    both fp32: the normalized weights, dropped, and the scaled cotangents. Its bf16 cotangents are narrowed
    saturating by its family (`Family.formed`, natively a pair per saturating conversion instruction)."""
    family = walk.program.family
    (q_slot, do_slot), (keys, values) = slots, resident
    held, values_t = keys.transpose((1, 0)), values.transpose((1, 0))
    # S's products and dP's, issued together (`Issuer.summed_together`).
    score_products = (lambda acc: family.products(acc, q_slot, held),
                      lambda acc: family.products(acc, _read(do_slot), values_t))
    if not family.operands_in_registers:
        rows = tuple(_read(row) for row in rows)
        if not walk.scaled:
            # Read ahead of the products; when queries prescale in registers (`scaled`), defer until after
            # `S` so document bounds/ids do not stay live beside the register query operand.
            coords = _read(coords)
    if _splits_scores(walk):
        # Read ahead of the products, or on a scaled walk bound after S's product (below).
        tile_coords = coords

        def prepare_weights(s):
            if masked is None:
                exps, w, sl = lax.cond(
                    whole,
                    lambda: _score_weights(
                        walk, _read(tile_coords), (), s, rows[0], rows[1], masked=False)[:3],
                    lambda: _score_weights(
                        walk, _read(tile_coords), (), s, rows[0], rows[1], masked=True)[:3],
                )
                sn = None
            else:
                exps, w, sl, sn = _score_weights(walk, _read(tile_coords), (), s, rows[0], rows[1],
                                                 masked=masked)
            if on_weights is not None and not whole_operands:
                on_weights(algebra.value_weights(exps, w, q_slot.dtype, walk.dropped))
            return w, sl, sn

        if walk.scaled or on_weights is not None:
            # Free S before allocating dP so peak registers hold at the deepest ring while overlapping dV
            # with dP and `_score_cotangents` via `product_with`.
            if walk.scaled:
                s = family.registers_product(by_power(family.left_of(q_slot), walk.spec.prescale), held)
                tile_coords = _read(coords)
            else:
                s = family.product(q_slot, held, shape)
            weights, slopes, seen = prepare_weights(s)
            if after_weights is not None and not whole_operands:
                _, dp = family.product_with(_read(do_slot), values_t, shape, after_weights)
            else:
                dp = family.product(_read(do_slot), values_t, shape)
        else:
            # S's weights made as dP runs on (`Issuer.summed_together`'s `then`), in shared-keys steps.
            (weights, slopes, seen), dp = (read() for read in family.summed_together(
                (shape, shape), score_products, then=(prepare_weights, None)))
            if after_weights is not None and not whole_operands:
                after_weights()
        exponentials = weights
        if masked is None:
            def pull_cotangents(*, is_masked: bool):
                coords_now = _read(tile_coords)
                sn = algebra.seen(walk.spec, coords_now, weights) if is_masked else None
                return gradient.pulled(_score_cotangents(coords_now, weights, dp, rows[2], rows[3], sn),
                                       slopes, sn, ())[0]
            cotangents = lax.cond(whole, functools.partial(pull_cotangents, is_masked=False),
                                  functools.partial(pull_cotangents, is_masked=True))
        else:
            cotangents = _score_cotangents(_read(tile_coords), weights, dp, rows[2], rows[3], seen)
            cotangents = gradient.pulled(cotangents, slopes, seen, ())[0]
    else:
        if walk.scaled:
            s = family.registers_product(by_power(family.left_of(q_slot), walk.spec.prescale), held)
            dp = family.product(_read(do_slot), values_t, shape)
        else:
            s, dp = (read() for read in family.summed_together((shape, shape), score_products))

        def scores(*, is_masked: bool):
            # A tile every query sees whole (`is_masked` False) takes no mask (`_dq_step`'s choice).
            tile_coords = _read(coords)
            exps, w, cot, sl, sn = _scores(walk, tile_coords, (), s, dp, *rows, masked=is_masked)
            multiplier = algebra.drawn(tile_coords, tile_coords.q_pos, tile_coords.k_pos)
            if multiplier is not None:
                exps, w = exps * multiplier, w * multiplier
            return exps, w, gradient.pulled(cot, sl, sn, ())[0]
        if masked is None:
            # Read rows ahead of `lax.cond`: `rings.Slots` caches its first read, so reading inside one
            # branch would leak that branch's tracer into the other branch.
            rows = tuple(_read(row) for row in rows)
            exponentials, weights, cotangents = lax.cond(whole, functools.partial(scores, is_masked=False),
                                                         functools.partial(scores, is_masked=True))
        else:
            exponentials, weights, cotangents = scores(is_masked=masked)
    if whole_operands:
        return weights, cotangents * walk.grad_scale
    if q_slot.dtype == jnp.bfloat16:
        # The fast form's one saturating part (`cotangent_parts`'), formed by the family (`Family.formed`:
        # natively a pair a `cvt.rn.satfinite`, the same bits).
        (part,) = family.formed(cotangents * walk.grad_scale, 1, walk.interpret)
    else:
        part = mosaic.unscaled_part(*algebra.cotangent_parts(cotangents * walk.grad_scale, q_slot.dtype,
                                                             accurate=False))
    return algebra.value_weights(exponentials, weights, _read(do_slot).dtype, walk.dropped), part


def _score_logits(walk: _Backward, coords: algebra.Coords, params: tuple, s, *, masked: bool):
    """Shared mask and hooked-logits prologue for `_score_weights` and `_scores`."""
    if walk.hooked[0]:
        # Hold query places in the accumulator's layout (matching `attention_mosaic_forward._step`) so
        # row-indexed hooks (`q_pos[:, :1]`) lower at 32-row tiles on `mma.sync`.
        coords = coords._replace(q_pos=walk.program.family.as_tile(coords.q_pos))
    seen = algebra.seen(walk.spec, coords, s) if masked else None
    how = walk.how
    logits, slopes = gradient.tile_logits(coords.hooked(walk.spec.score_mod), s, seen, coords.q_pos,
                                         coords.k_pos, params,
                                         scale=walk.spec.scale if how.factor is None else 1.0, slopes=True)
    return logits, slopes, seen


def _score_weights(walk: _Backward, coords: algebra.Coords, params: tuple, s, peak, total, *,
                   masked: bool):
    """First half of `_scores`: mask, hooked logits + slopes, and derived unnormalized and normalized weights
    from `s`, `peak`, and `total` (runnable while `dP` is in flight)."""
    logits, slopes, seen = _score_logits(walk, coords, params, s, masked=masked)
    exponentials, weights = derived_weights(
        keys_first=bool(coords.keys_first), how=walk.how, accurate=walk.accurate,
        inverted=walk.inverted).mapped({"logits": logits, "peak": _read(peak), "total": _read(total)})
    return exponentials, weights, slopes, seen


def _score_cotangents(coords: algebra.Coords, weights, dp, anchor, delta, seen, *, at_anchor=None):
    """Second half of `_scores` for undropped fast-form walks: derived score cotangents from normalized
    `weights` and `dp`."""
    tiles = {"weights": weights, "products": dp, "anchor": _read(anchor), "delta": _read(delta)}
    if seen is not None:
        tiles["seen"] = seen
    if at_anchor is not None:
        tiles["at_anchor"] = at_anchor
    return derived_from_weights(keys_first=bool(coords.keys_first), masked=seen is not None,
                                anchored=at_anchor is not None).mapped(tiles)


def _scores(walk: _Backward, coords: algebra.Coords, params: tuple, s, dp, peak, total, anchor, delta,
            chosen, *, masked: bool):
    """A backward tile's weights unnormalized and over `total`, its score cotangents
    (`attention_backward_algebra.softmax_cotangents`) and the score hook's slopes (`gradient.tile_logits`),
    from its products `s` and `dp`, its coordinates, its hook parameters `params`, its mask (`algebra.seen`
    where `masked`) and its queries' statistics, each a vector or a function reading it where it is used (a
    stream's stage, `_dkv_step`)."""
    multiplier = algebra.drawn(coords, coords.q_pos, coords.k_pos)
    if not walk.accurate and multiplier is None:
        exponentials, weights, slopes, seen = _score_weights(walk, coords, params, s, peak, total,
                                                             masked=masked)
        # On the MXU, dP from a tiled matmul and its centre from a row dot can round differently even
        # when they are the very same inner product. Other keys keep their normal subtraction order.
        at_anchor = (coords.k_pos == coords.queries(_read(chosen), coords.k_pos)
                     if uses_anchor_key(walk.program.family, walk.dropped) else None)
        cotangents = _score_cotangents(coords, weights, dp, anchor, delta, seen, at_anchor=at_anchor)
        return exponentials, weights, cotangents, slopes, seen
    logits, slopes, seen = _score_logits(walk, coords, params, s, masked=masked)
    # A dropping anchor's centre can survive where its tile's product rounds to zero before the multiplier
    # joins it; take its self-difference as 0 as the accurate form does. The undropped fast form omits it.
    at_anchor = coords.k_pos == coords.queries(_read(chosen), coords.k_pos)
    tiles = {"logits": logits, "products": dp, "peak": _read(peak), "total": _read(total),
             "anchor": _read(anchor), "delta": _read(delta), "at_anchor": at_anchor}
    if multiplier is not None:
        tiles["keep"] = multiplier
    if seen is not None:
        tiles["seen"] = seen
    forms = derived_cotangents(bool(coords.keys_first), multiplier is not None, seen is not None, walk.how,
                               walk.accurate, anchored=True, inverted=walk.inverted)
    exponentials, weights, cotangents = forms.mapped(tiles)
    return exponentials, weights, cotangents, slopes, seen
def _rescaled_parts(walk: _Backward, acc, shift, rhs, refs: tuple, staged: tuple = ()):
    """An fp16 step's accumulator `acc` (dV's or dK's) taken to its walk's new scale (`shift`,
    `precision.scalar_power2`, a power of two at most 1) before its operand's two fp16 parts' products over
    `rhs` issue into it from their staged `refs`; `staged` the parts each staged into its ref just before its
    product (the fused launch's order, `attention_mosaic_fused._sixteen_step`), none where they are staged
    already (the cooperative launch's exchange, `attention_mosaic_coop._sixteen_step`)."""
    family = walk.program.family
    acc = family.rescaled_products(acc, lambda value: scalar_power2(value, shift), (), rhs,
                                   walk.interpret)
    for index, ref in enumerate(refs):
        if staged:
            family.staged(staged[index], ref)
        acc = family.products(acc, ref.transpose((1, 0)), rhs)
    return acc


def _parts_dq(walk: _Backward, refs: tuple, keys, shape: tuple[int, int], exponent) -> jax.Array:
    """An fp16 step's dQ: its score cotangents' two staged fp16 parts (`refs`) times `keys`, summed and taken
    back by their scale `exponent` (`algebra.running_restored`)."""
    family = walk.program.family
    low, high = refs
    return algebra.running_restored(family.product(low, keys, shape) + family.product(high, keys, shape),
                                    exponent)


def _dq_added(walk: _Backward, dq_ref, out_smem, place: tuple, index, q_first, dq, *,
              columns: tuple[pl.Slice, int] | None = None) -> None:
    """A fused dK/dV consumer's tile `dq` added into dQ at its queries from `q_first` (`place` its row and
    head), through its output stage, free until its dK and dV are stored (None where the family's adds read
    no stage, `Transport.adds_through_shared`); interpreted, into a copy of the consumer's own
    (`Family.added`). Where the stage holds several tiles'
    rows (its keys' rows twice a query tile's), a query tile's add takes the next slot of them in turn, so
    it waits for none of the earlier adds' reads of their own (`added`'s `pending`): FlashAttention 3's
    dQ reduce runs off the consumers' path."""
    row, head = place
    rows = dq.shape[0]
    # Its share of the head's columns where its program's consumers share dQ (`columns`: the share and the
    # head's width).
    share, width = (None, dq.shape[1]) if columns is None else columns
    view = dq_ref.at[index if walk.interpret else 0,
                     *head_slice(walk.program.family, row, head, pl.ds(q_first, rows), dq_ref.dtype,
                                 width=width)]
    if share is not None:
        view = view.at[:, share]
    if out_smem is None:
        walk.program.family.added(dq, view, walk.interpret, smem=None)
        return
    if out_smem.ndim == 4:
        walk.program.family.added(dq, view, walk.interpret, smem=out_smem.at[index, :, pl.ds(0, rows)])
        return
    slots = out_smem.shape[1] // rows
    slot = lax.rem(lax.div(q_first, rows), slots) if slots > 1 else 0
    walk.program.family.added(dq, view, walk.interpret, smem=out_smem.at[index, pl.ds(slot * rows, rows)],
                              pending=slots - 1)


def _query_program(program: _Program, streams, k_ref, v_ref, spans, *, score: tuple = ((), ()), heads: int,
                   kv_heads: int, queries: int, consumers: int, grid: tuple[int, ...] = (),
                   grid_names: tuple[str, ...] = ("heads",)) -> tuple:
    """A program over query tiles' place and key streams (the dQ launch's and dropout's first pass's): its
    batch row and query head, its key and value views (`_views_of`) and those of its score hook's parameters
    that ride them (`score`, their refs and kinds: `score_views`), their streams opened, its consumers'
    first query (`_Program.query_tile`, a tile each) and the key tiles any of them reads (`_Program.reach`,
    `_streamed`)."""
    block_q, family = program.tiles.block_q, program.family
    row, head = batch_head(family, heads, grid, grid_names)
    pair = consumers * block_q
    refs, kinds = score
    views = _views_of(family, {"keys": k_ref, "values": v_ref}, row, lax.div(head, heads // kv_heads),
                      heads=kv_heads)
    if riding(family, kinds, "keys"):
        views |= score_views(family, refs, kinds, "keys", row, head, program.query_tile(queries // pair),
                             band=(pair, program.tiles.block_k))
    if spans is not None and spans.walk_count is not None:
        # Each step's key tiles, read through its pair's ranges where its walk is indexed
        # (`_Program.tile_of`).
        views = indexed_views(views, program.tile_of(program.query_tile(queries // pair) * pair, spans, row))
    streams = family.opened(streams, views)
    pair_first = program.query_tile(queries // pair) * pair
    streamed = _streamed([program.reach(pair_first + index * block_q, spans, row)[:2]
                          for index in range(consumers)])
    return row, head, views, streams, pair_first, streamed


def _query_tile_loaded(family: mosaic.Family, refs: tuple, smem: tuple, loaded: tuple, place: tuple, first,
                       index, *, issued=True) -> None:
    """Consumer or holder `index`'s resident tile from `first`, each `(ref, smem)` of `refs` and `smem`
    loaded whole against its `loaded` barrier at the program's batch row and head (`place`), the copies
    issued where `issued` (one consumer's when multiple consumers share a tile)."""
    row, head = place
    family.loaded(tuple(
        (ref.at[head_slice(family, row, head, pl.ds(first, stage.shape[1]), ref.dtype,
                           width=stage.shape[-1])],
         stage.at[index], barrier.at[index])
        for ref, stage, barrier in zip(refs, smem, loaded, strict=True)), issued=issued)


def _peak_live_tiles(jaxpr: jax_core.Jaxpr, tile: tuple[int, int]) -> int:
    """Peak live `tile`-shaped arrays across `jaxpr`, recursively counting nested-call transients beyond
    the inputs already live in the parent frame (`programs.live`)."""
    peak = len(tile_values(jaxpr.outvars, tile))
    for eqn, before, _, during in tile_lifetimes(jaxpr, tile):
        peak = max(peak, len(during))
        for sub in jax_core.jaxprs_in_params(eqn.params):
            used = tile_values(sub.outvars, tile)
            for inner in programs.live(sub.eqns, sub.outvars):
                used.update(tile_values(inner.invars, tile))
            shared_in = len(tile_values(sub.invars, tile) & used)
            peak = max(peak, len(before) + _peak_live_tiles(sub, tile) - shared_in)
    return peak


def _trace_step_tile_count(*, block_q: int, block_k: int, backward: bool, natural_form: bool,
                           scaled: bool, accurate: bool, dropped: bool, dtype: str,
                           score_mod: Callable | None, score_types: tuple[tuple[Kind, str], ...],
                           form: str, ids: bool, ragged_q: bool, ragged_k: bool, span_runs: int,
                           raw: bool, natural: bool, subtracted: bool,
                           keys_first: bool = False, fused: bool = False) -> int:
    """Trace the emitted step (`_scores` / `algebra.modify` + `peak` + `weights`) at its `(block_q, block_k)`
    geometry, orientation, pullback, `algebra.recompute` mode, and `algebra.seen` visibility (`span_runs`
    intervals) and return its peak live 2D score tiles."""
    tile = (block_k, block_q) if keys_first else (block_q, block_k)
    out_dtype = jnp.dtype(dtype)
    s_in, row = jax.ShapeDtypeStruct(tile, jnp.float32), jax.ShapeDtypeStruct((block_q,), jnp.float32)
    chosen_in = jax.ShapeDtypeStruct((block_q,), jnp.int32)
    q_pos, k_pos = jax.ShapeDtypeStruct(tile, jnp.int32), jax.ShapeDtypeStruct(tile, jnp.int32)
    param_avals = tuple(jax.ShapeDtypeStruct(() if kind is Kind.HEAD else tile, jnp.dtype(dt))
                        for kind, dt in score_types)
    kinds = tuple(kind for kind, _ in score_types)
    has_mask = form != "full" or ids or ragged_q or ragged_k
    spec = algebra.Forward(form, block_k - 1 if ragged_k else block_k, ids=ids, scale=1.0 / 8.0,
                           natural=natural_form or natural, headroom=scaled, score_mod=score_mod,
                           queries=block_q - 1 if ragged_q else None,
                           walked_keys=block_k if ragged_k else None,
                           subtracted=subtracted if raw else False)
    span_avals = ((jax.ShapeDtypeStruct((block_q,), jnp.int32),
                   jax.ShapeDtypeStruct((block_q,), jnp.int32)) * span_runs)
    id_avals = (jax.ShapeDtypeStruct((block_q,), jnp.int32),
                jax.ShapeDtypeStruct((block_k,), jnp.int32)) if span_runs and ids else ()
    drop_avals = ((jax.ShapeDtypeStruct((), jnp.uint32), jax.ShapeDtypeStruct((), jnp.uint32),
                   jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32))
                  if dropped else ())
    n_span, n_id, n_drop = len(span_avals), len(id_avals), len(drop_avals)
    extra_avals = (*span_avals, *id_avals, *drop_avals)
    n_extra = len(extra_avals)

    def build_coords(q, k, extra):
        span_args = (tuple((extra[2 * i], extra[2 * i + 1]) for i in range(span_runs))
                     if span_runs else None)
        id_args = extra[n_span:n_span + n_id] if n_id else None
        drop_args = extra[n_span + n_id:n_span + n_id + n_drop]
        draw = Draw((drop_args[0], drop_args[1]), drop_args[2], drop_args[3], 0.1) if drop_args else None
        return algebra.Coords(q, k, spans=span_args, ids=id_args, drop=draw, keys_first=keys_first)

    if backward:
        family = bundle("v5e", jnp.bfloat16)
        assert family is not None
        tiles = BackwardTiles(max(block_q, family.rows), max(block_k, family.rows), 2, 1,
                              fused=fused, family=family.name)
        prog = _Program(family, tiles, 1, 1, spec.keys, spec.form == "causal")
        walk = _Backward(prog, spec, accurate=accurate, consumers=1, interpret=False, fused=fused,
                         kinds=kinds, approx_math=not accurate, hooked=(False, False), dropped=dropped,
                         reduces=False, inverted=keys_first or fused)

        def backward_step(s, dp, peak, total, anchor, delta, q, k, chosen, carry_row, *rest):
            extra, params = rest[:n_extra], rest[n_extra:]
            coords = build_coords(q, k, extra)
            exps, weights, ds, slopes, seen = _scores(walk, coords, params, s, dp, peak, total, anchor,
                                                      delta, chosen, masked=has_mask)
            if keys_first:
                ds_out, param_grads = gradient.pulled(ds, slopes, seen, kinds, KEY_ROWS)
                kept = tuple(grad for grad in param_grads if grad is not None)
                weights_out = (algebra.value_weights(exps, weights, out_dtype, dropped) if fused
                               else algebra.value_parts(weights, out_dtype))
                return weights_out, ds_out.astype(out_dtype), *kept
            if fused:
                ds_out = gradient.pulled(ds, slopes, seen, ())[0]
                return algebra.value_weights(exps, weights, out_dtype, dropped), ds_out.astype(out_dtype)
            empty = jnp.zeros((), jnp.float32)
            summed = tuple(kind in DQ_GRADS for kind in kinds)
            sums = gradient.DqSums(empty, carry_row, carry_row, (carry_row,) * len(kinds),
                                   (carry_row,) * len(kinds), empty, carry_row, carry_row)
            terms, scaled_ds, keyed = gradient.dq_issued(
                sums, exps, ds, slopes, seen, out_dtype, total, scale=spec.scale,
                kinds=kinds, summed=summed, accurate=accurate, rows=True)
            parts = tuple(algebra.formed_parts(scaled_ds, out_dtype, accurate=accurate, rows=True))
            return (terms.residual, terms.mass, terms.grads, terms.weighed, terms.keyed_mass,
                    terms.keyed_shift, parts, keyed)

        jaxpr = jax.make_jaxpr(backward_step)(
            s_in, s_in, row, row, row, row, q_pos, k_pos, chosen_in, row, *extra_avals, *param_avals).jaxpr
    else:
        def forward_step(s, m, l_val, q, k, *rest):
            extra, params = rest[:n_extra], rest[n_extra:]
            coords = build_coords(q, k, extra)
            mod = algebra.modify(spec, s, coords, params, masked=has_mask)
            new_m, alpha = algebra.peak(spec, m, mod)
            w = algebra.weights(spec, mod, new_m)
            keep = algebra.drawn(coords, q, k)
            if keep is not None:
                w = w * keep
            if scaled:
                exp = jnp.ones((block_q,), jnp.int32)
                held = algebra.Scaled(exp, exp, algebra.raised_weights(spec, mod, lambda: new_m))
                return (*algebra.at_scale(w, held), new_m, alpha)
            return w.astype(out_dtype), algebra.total(l_val, alpha, w), new_m

        jaxpr = jax.make_jaxpr(forward_step)(
            s_in, row, row, q_pos, k_pos, *extra_avals, *param_avals).jaxpr
    return _peak_live_tiles(jaxpr, tile)


_STEP_TILE_CACHE: dict[Hashable, tuple[tuple[weakref.ref, ...], int]] = {}
_TRACE_Q, _TRACE_K = 128, 256


def step_live_tiles(block_q: int, block_k: int, *, spec: algebra.Forward, backward: bool = False,
                    natural_form: bool = False, scaled: bool = False, accurate: bool = False,
                    dropped: bool = False, dtype=jnp.bfloat16, score_mod: Callable | None = None,
                    score_types: tuple = (), keys_first: bool = False, fused: bool = False,
                    runs: int = 1) -> tuple:
    """Live score tiles in TPU VMEM derived by tracing the emitted step, cached via `tuning._held_key`.
    Hookless calls are shape-invariant once visibility facts (`ragged_q`, `ragged_k`) are fixed and share one
    canonical non-square trace `(_TRACE_Q, _TRACE_K)`; hook-bearing calls trace at `(block_q, block_k)`
    so geometry-dependent score hooks reflect their actual tile live set."""
    dtype_name = jnp.dtype(dtype).name
    typed_scores = tuple((kind, jnp.dtype(dt).name) for kind, dt in score_types)
    ragged_q = algebra.padded_queries(spec) is not None
    ragged_k = spec.form != "spans" and (spec.keys % block_k != 0 or spec.walked_keys is not None)
    span_runs = max(1, runs) if spec.form == "spans" else 0
    form, ids, raw, natural, subtracted = spec.form, spec.ids, spec.raw, spec.natural, spec.subtracted
    leaves: list = []
    hook_key = None if score_mod is None else tuning._held_key(score_mod, leaves)
    trace_q, trace_k = (_TRACE_Q, _TRACE_K) if score_mod is None else (block_q, block_k)
    cache_key: Hashable = (trace_q, trace_k, backward, natural_form, scaled, accurate, dropped, dtype_name,
                           hook_key, typed_scores, form, ids, ragged_q, ragged_k, span_runs, raw, natural,
                           subtracted, keys_first, fused)
    tile = (block_k, block_q) if keys_first else (block_q, block_k)
    entry = _STEP_TILE_CACHE.get(cache_key)
    if entry is not None and all(ref() is leaf for ref, leaf in zip(entry[0], leaves, strict=True)):
        return ((tile, jnp.float32),) * entry[1]
    count = _trace_step_tile_count(
        block_q=trace_q, block_k=trace_k, backward=backward, natural_form=natural_form,
        scaled=scaled, accurate=accurate, dropped=dropped, dtype=dtype_name,
        score_mod=score_mod, score_types=typed_scores, form=form, ids=ids, ragged_q=ragged_q,
        ragged_k=ragged_k, span_runs=span_runs, raw=raw, natural=natural, subtracted=subtracted,
        keys_first=keys_first, fused=fused)
    try:
        refs = tuple(weakref.ref(leaf, lambda _, key=cache_key: _STEP_TILE_CACHE.pop(key, None))
                     for leaf in leaves)
    except TypeError:
        return ((tile, jnp.float32),) * count
    _STEP_TILE_CACHE[cache_key] = (refs, count)
    return ((tile, jnp.float32),) * count


CUDA_GRID_Z_MAX = 65_535
"""Maximum extent of CUDA `gridDim.z`, where Mosaic GPU maps the leading axis of a 3D `grid`."""


def kv_working_bytes(keys: int, width: int, value_width: int, k_dtype, v_dtype, *, group: int) -> int:
    """Per-query-head K/V bytes streamed by a `q_tiles` launch (`group` query heads share one KV head)."""
    return keys * (width * jnp.dtype(k_dtype).itemsize + value_width * jnp.dtype(v_dtype).itemsize) // group


def k_working_bytes(queries: int, width: int, value_width: int, q_dtype, do_dtype, *, fused: bool) -> int:
    """Per-(batch, head) bytes streamed by a `k_tiles` backward program (Q, dO, four fp32/i32 row stats,
    and fp32 dQ when fused)."""
    return queries * (width * jnp.dtype(q_dtype).itemsize + value_width * jnp.dtype(do_dtype).itemsize
                      + 16 + (width * 4 if fused else 0))


def _l2_head_group(total: int, max_heads: int, unit: int = 1) -> int:
    """Largest divisor of `total` that is a multiple of `unit` and at most `max_heads` (`unit` if none)."""
    limit = min(total, max_heads) // unit * unit
    for group in range(limit, unit - 1, -unit):
        if group > 0 and total % group == 0:
            return group
    return unit if unit > 1 and total % unit == 0 else 1


def batch_head(family: mosaic.Family, heads: int, grid: tuple[int, ...],
               grid_names: tuple[str, ...]) -> tuple:
    """Program `(batch, head)` indices for a `launch_grid` launch, grouped along `groups`/`local_heads` or
    ungrouped along `batch`/`heads`."""
    if grid_names[0] != "groups":
        return family.program_index("batch"), family.program_index("heads")
    bh = family.program_index("groups") * grid[2] + family.program_index("local_heads")
    return lax.div(bh, heads), lax.rem(bh, heads)


def launch_grid(family: mosaic.Family, heads: int, batch: int, tiles: int, tile_name: str, *,
                causal: bool, working_bytes: int = 0, unit: int = 1
                ) -> tuple[tuple[int, int, int], tuple[str, str, str]]:
    """3D grid and axis names for an attention launch: on causal GPU launches (`family.budgets_registers`
    and `causal`, matching `_Program.query_tile`'s longest-first reversal and `_persisted`'s tile-major
    order), place `heads` on the trailing axis (CUDA `gridDim.x`, fastest varying) and `tiles` on the
    leading axis (`gridDim.z`, slowest) when `tiles` and `batch` fit `CUDA_GRID_Z_MAX` and the wave's
    `working_bytes` fits `GpuTarget.l2_bytes`. When all `batch * heads` streams would overflow L2, tile
    them into L2-fitting head groups `(groups, tiles, local_heads)` in multiples of `unit` (keeping GQA
    siblings together when `unit = heads // kv_heads`, or `(heads, batch, tiles)` when `group_heads == 1`),
    preserving longest-first causal order and atomic spread without L2 thrashing. Non-causal and
    block-spans calls keep `tiles` fastest so one head's Q/dO stays warm in L2."""
    if causal and family.budgets_registers and tiles <= CUDA_GRID_Z_MAX and batch <= CUDA_GRID_Z_MAX:
        l2 = generation.gpu_target().l2_bytes if working_bytes > 0 else None
        total = batch * heads
        if l2 is not None and total * working_bytes > l2:
            group_heads = _l2_head_group(total, l2 // working_bytes, unit)
            if group_heads > 1 and total // group_heads <= CUDA_GRID_Z_MAX:
                return (total // group_heads, tiles, group_heads), ("groups", tile_name, "local_heads")
            return (heads, batch, tiles), ("heads", "batch", tile_name)
        return (tiles, batch, heads), (tile_name, "batch", "heads")
    return (heads, batch, tiles), ("heads", "batch", tile_name)
