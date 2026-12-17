"""Dew: a mixture of experts' exchange over its expert axis, each device's rows moved to the shards holding
their experts and back in XLA's ragged all-to-all (`_exchanged`, each run cut into the updates a GPU's
multiprocessors take, `exchange_updates`), each round of at most a balanced share a pair of devices
(`exchange_share`), landing grouped by expert (`_landed`), a combined exchange's by its tokens' pairs with
the shards they reach (`_token_pairs`), and, under a recipe quantizing each row on its own, the rows a call
takes no derivative of moved as their codes and scales (`Wired`); `dew.nn.moe`'s exchange dispatch runs
them."""

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import Dtype
from jax.custom_derivatives import zero_from_primal

from dew.mesh import EXPERT_AXIS

from .derivative_kinds import Surrogate
from .derivatives import Realization, Reverse, Statement, bind
from .expert_routes import _inverted, expert_order
from .kernels import formats, generation, projections


def exchange_share(slots: int, shards: int) -> int:
    """The most rows one exchange round moves from a device of `slots` slots to one of `shards` shards
    (`_exchange_shard`, before what a capacity lets it keep): its balanced share. A shard's receiving buffer
    holds every sender's share once, and XLA keeps an exchange's buffers in the collectives' own memory, which
    a share past the balanced one (half again, so a run a token past it took one round) overflowed at an
    expert-parallel step's start. A pair's run past it takes further rounds of it."""
    return -(-slots // shards)


def exchange_updates(rows: int, pieces: int) -> int | None:
    """How many updates `_exchanged` cuts each of a device's `pieces` into: XLA's ragged all-to-all runs one
    block of 128 threads an update (`RaggedAllToAll`'s thunk, its runtime's ragged_all_to_all.cc), so one
    piece an expert keeps a GPU to as many blocks as there are experts, 8 of a B300's 148 multiprocessors at
    eight. A GPU's piece is cut into the fewest updates, a power of two, that put two blocks on each of its
    multiprocessors over the pieces, at most a row each (`rows`, the most a piece holds); one where its target
    states no multiprocessors, or no GPU runs it; None where a CPU runs it, which moves each peer's pieces as
    one block (`_blocked`)."""
    if generation.backend() == 'cpu':
        return None
    target = generation.gpu_target() if generation.backend() == 'gpu' else None
    if target is None or target.multiprocessors is None:
        return 1
    wanted = -(-2 * target.multiprocessors // pieces)
    return max(1, min(rows, 1 << (wanted - 1).bit_length()))


class Runs(NamedTuple):
    """One device's runs of an exchange over the expert axis (`_exchanged`), as many a peer, peer by peer:
    where each starts in this device's own buffer (`here`), its rows (`sizes`) and where it starts in the
    peer's (`there`). An exchange's sent runs and received runs are its reverse's received and sent."""

    here: jax.Array
    sizes: jax.Array
    there: jax.Array


WIRES = ('blockwise_fp8', 'mxfp8')
"""The low-precision recipes whose quantization of a row is the row's own (blockwise FP8's 1 x 128 tiles at
power-of-two scales, MXFP8's 1 x 32 blocks at E8M0 scales), so an exchange a call takes no derivative of
moves an expert layer's rows as their codes and scales (`Wired`), which its projection quantizing the landed
rows again reads exactly: a row's codes times its scales quantize to the same values (a 1 x 128 tile's
largest code 224 at half its scale, its codes doubled). NVFP4's tensor scale is every row's together, its
rows moved as they are."""


class Wired(NamedTuple):
    """Rows an exchange moves as a recipe's quantization of them (`_exchanged`'s `wired`): each row's codes'
    bytes and its scales' after them, `[rows, depth + scale bytes]` uint8 (`wired_rows`), so one exchange
    moves a row's codes and scales by its one index, and the recipe (`WIRES`)."""

    payload: jax.Array
    recipe: str


def wired_rows(recipe: str, rows: jax.Array) -> Wired:
    """`rows` (`[count, depth]`) as `recipe`'s quantization of each (`WIRES`): blockwise FP8's E4M3 codes
    and fp32 power-of-two scales a 1 x 128 tile (`projections.rows_quantized`), or MXFP8's E4M3 codes and E8M0
    scales a 32-wide block (`formats.MxFp8.quantized`), their bytes side by side a row: a bf16 row's bytes
    about halved."""
    if recipe == 'blockwise_fp8':
        codes, scales = projections.rows_quantized(rows)
    else:
        quantized = formats.MxFp8.quantized(rows)
        codes, scales = quantized.codes, quantized.scales
    parts = [jax.lax.bitcast_convert_type(part, jnp.uint8) for part in (codes, scales)]
    return Wired(jnp.concatenate([part.reshape(rows.shape[0], math.prod(part.shape[1:])) for part in parts],
                                 axis=-1), recipe)


def wire_decoded(recipe: str, payload: jax.Array, depth: int, dtype: Dtype) -> jax.Array:
    """Rows of `depth` values from their `recipe` quantization's bytes (`wired_rows`'s `payload`), each code
    times its scale in `dtype`: exact, an E4M3 code times a power of two being held by any float of eight
    exponent bits wherever it is normal there; a row of zero bytes zero."""
    codes = jax.lax.bitcast_convert_type(payload[:, :depth], jnp.float8_e4m3fn)
    held = payload[:, depth:]
    if recipe == 'mxfp8':
        return formats.MxFp8(codes, jax.lax.bitcast_convert_type(held, jnp.float8_e8m0fnu)).decoded(dtype)
    scales = jax.lax.bitcast_convert_type(held.reshape(held.shape[0], held.shape[1] // 4, 4), jnp.float32)
    blocks = codes.astype(jnp.float32).reshape(codes.shape[0], scales.shape[1], -1) * scales[..., None]
    return blocks.reshape(codes.shape).astype(dtype)


def _exchanged(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, *,
               updates: int | None, wired: Wired | None = None) -> jax.Array:
    """`output` with `operand`'s `sent` runs exchanged into it over the expert axis, each peer's `received`
    runs landing where they start here (`_ragged`, each run cut into `updates` updates). Its rows the exchange
    writes hold zeros in `output` (a fresh buffer, or one an earlier round of the exchange wrote elsewhere),
    so it is `output` plus the exchange into zeros (the meaning, `_exchange`): its reverse sends the
    cotangent's received runs back as they came over the held runs alone, with no exchange of their offsets
    and no mask of the rows written, and passes the cotangent to `output` whole. With `wired`, a call taking
    no derivative of it moves the operand's rows as their recipe's quantization (`Wired`, its bytes a row
    about half a bf16 row's), landing decoded; one differentiating it, as they are (`_wired_exchange`)."""
    if wired is None:
        return _exchange(updates)(operand, output, *sent, *received)
    return _wired_exchange(updates, wired.recipe)(operand, wired.payload, output, *sent, *received)


@functools.cache
def _exchange(updates: int | None) -> Callable:
    """`_exchanged` of `updates` updates a run, bound with its reverse (`bind`'s stated reverse)."""
    def moved(operand, output, *runs):
        return _ragged(operand, output, Runs(*runs[:3]), Runs(*runs[3:]), updates=updates)

    def meaning(operand, output, *runs):
        return output + moved(operand, jnp.zeros_like(output), *runs)

    def pulled(saved, operands, cotangent, live):
        del saved
        operand, sent, received = operands[0], Runs(*operands[2:5]), Runs(*operands[5:])

        def cotangent_of(index: int):
            if index == 0:
                return _ragged(cotangent, jnp.zeros_like(operand), received, sent, updates=updates)
            return cotangent if index == 1 else zero_from_primal(operands[index])

        return tuple(cotangent_of(index) for index in live)

    return bind(Statement("test_an_expert_exchange_holds_every_order", meaning=meaning),
                Realization(moved, pulled=pulled))


@functools.cache
def _wired_exchange(updates: int | None, recipe: str) -> Callable:
    """`_exchanged` of rows moved as `recipe`'s quantization of them (`Wired`), `updates` updates a run,
    bound with its reverse (a surrogate's, `bind`'s reverse law): its value, where no derivative is taken,
    the operand's quantized rows' bytes exchanged and decoded where they land (`wire_decoded`); where one
    is, the operand's own rows exchanged as they are, its reverse the operand's own exchange's (the
    cotangent's received runs sent back over the held runs in the rows' own dtype). A recipe's weight
    gradient reads its product's rows as they are, quantized along the tokens
    (`projections.recipe_projection`), which no row's codes along its depth hold, so a differentiated
    exchange's every gradient is the unwired one's; its forward is as well, the recipe quantizing the landed
    rows to the codes the wire would move (`WIRES`)."""
    def value(operand, payload, output, *runs):
        del operand
        sent, received = Runs(*runs[:3]), Runs(*runs[3:])
        landed = _ragged(payload, jnp.zeros((output.shape[0], payload.shape[1]), payload.dtype), sent,
                         received, updates=updates)
        return output + wire_decoded(recipe, landed, output.shape[-1], output.dtype)

    def forward(operand, payload, output, *runs):
        # The rows as they are, the codes and scales unread; the operand's rows and dtype alone (no width),
        # and the runs, for the reverse.
        del payload
        moved = _ragged(operand, output, Runs(*runs[:3]), Runs(*runs[3:]), updates=updates)
        return moved, (operand[:, :0], runs)

    def backward(saved, cotangent):
        held, runs = saved
        sent, received = Runs(*runs[:3]), Runs(*runs[3:])
        rows = jnp.zeros((held.shape[0], cotangent.shape[-1]), held.dtype)
        returned = _ragged(cotangent.astype(held.dtype), rows, received, sent, updates=updates)
        return (returned, None, cotangent, *(None,) * len(runs))

    return bind(Statement("test_a_wired_expert_exchange_holds_every_reverse_order",
                          law=Reverse(forward, backward)), Realization(value, kind=Surrogate()))


def _ragged(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, *,
            updates: int | None) -> jax.Array:
    """`jax.lax.ragged_all_to_all` over the expert axis of `operand`'s `sent` runs into `output`, each peer's
    `received` runs landing where they start here, each run cut into `updates` updates of a run's length over
    them (`exchange_updates`), the last ones short or empty: each row moved once to the place it moves to
    whole, so the result is the whole run's. A receiver cuts what it receives as its sender cuts what it
    sends, both from the run's length. Where `updates` is None, a CPU's, each peer's runs move as one block
    (`_blocked`)."""
    if updates is None:
        return _blocked(operand, output, sent, received)
    if updates == 1:
        return jax.lax.ragged_all_to_all(operand, output, *sent, received.sizes, axis_name=EXPERT_AXIS)
    step = jnp.arange(updates, dtype=sent.sizes.dtype)

    def cut(sizes: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Each run's updates from its start, `[shards, updates]` flattened run by run, and their sizes: an
        # empty one's start the run's end, within what the run reads and writes.
        length = -(-sizes // updates)
        starts = jnp.minimum(step[None, :] * length[:, None], sizes[:, None])
        return starts, jnp.clip(sizes[:, None] - starts, 0, length[:, None]).ravel()

    starts, sending = cut(sent.sizes)
    _, receiving = cut(received.sizes)
    return jax.lax.ragged_all_to_all(operand, output, (sent.here[:, None] + starts).ravel(), sending,
                                     (sent.there[:, None] + starts).ravel(), receiving, axis_name=EXPERT_AXIS)


def _blocked(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs) -> jax.Array:
    """`_ragged` on a CPU: each peer's `sent` runs read back to back into one block of the operand's rows,
    the blocks moved in one all-to-all, and each peer's `received` runs written where they land here. A CPU's
    ragged all-to-all moves every run padded to the operand's rows (JAX's `_padded_ragged_all_to_all`), so a
    peer's runs move as one run of it does, however many they are (an exchange's pieces, `_landed`)."""
    peers, block = jax.lax.axis_size(EXPERT_AXIS), operand.shape[0]

    def placed(runs: Runs) -> tuple[jax.Array, jax.Array]:
        # Each place of each peer's block, `[peers, block]`: the row here of the run holding it, the runs
        # back to back from the block's first place, and whether one holds it.
        sizes = runs.sizes.reshape(peers, -1)
        ends = jnp.cumsum(sizes, axis=1)
        at = jnp.arange(block, dtype=sizes.dtype)
        run = jax.vmap(lambda bounds: jnp.searchsorted(bounds, at, side='right'))(ends)
        starts = runs.here.reshape(peers, -1) - (ends - sizes)
        held = run < sizes.shape[1]
        return jnp.take_along_axis(starts, jnp.minimum(run, sizes.shape[1] - 1), axis=1) + at, held

    rows, held = placed(sent)
    blocks = operand[jnp.where(held, rows, 0)]
    blocks = jnp.where(jnp.expand_dims(held, tuple(range(2, blocks.ndim))), blocks, 0)
    arrived = jax.lax.all_to_all(blocks, EXPERT_AXIS, 0, 0)
    rows, held = placed(received)
    return output.at[jnp.where(held, rows, output.shape[0]).ravel()].set(
        arrived.reshape(-1, *operand.shape[1:]).astype(output.dtype), mode='drop')


class Landed(NamedTuple):
    """A round of `_exchange_shard` on one device, run by run cut into its pieces, one a receiving shard's
    expert (`[shards * experts a shard]`, peer by peer): the pieces it sends (`sent`) and those it receives
    (`received`, its own experts', the exchange's reverse's sent), each expert's rows it receives
    (`groups`) and each received row's expert (`grouped`, the experts' count past them)."""

    sent: Runs
    received: Runs
    groups: jax.Array
    grouped: jax.Array


def _landed(counts: jax.Array, start, share: int, base: jax.Array | None = None) -> Landed:
    """Where a round of `_exchange_shard` moves its rows, from the exchange's counts alone (`counts`,
    `[sender, expert]`, the slots each device holds for each expert): each sender's run to each shard sorted
    by the shard's experts, the round's window of `share` rows of it from `start`, cut into one piece an
    expert, the runs from each sender's `base` in its buffer where given (`[sender]`: a combined exchange's
    round's counts, its slots past those of earlier rounds). A piece lands on its shard where its rows stand
    grouped by expert, sender by sender within an expert, so the shard's projection reads its received rows
    as they lie, the padding past them; it comes back where it was sent from."""
    shards = counts.shape[0]
    pieces = counts.reshape(shards, shards, -1)
    ends = jnp.cumsum(pieces, axis=-1)
    begins = ends - pieces
    # Each piece's rows in the window, `[sender, receiver, expert]`, from its first one there (an empty
    # piece's start within its run, as XLA checks every update's offset).
    taken = jnp.maximum(jnp.minimum(ends, start + share) - jnp.maximum(begins, start), 0)
    lows = jnp.minimum(jnp.maximum(begins, start), ends)
    # Where each piece starts on its sender, after the sender's runs for every earlier shard, and where it
    # lands on its receiver: after the receiver's earlier experts' groups and the expert's earlier senders.
    table = pieces.sum(-1)
    here = (jnp.cumsum(table, axis=1) - table)[..., None] + lows
    if base is not None:
        here = here + base[:, None, None]
    groups = taken.sum(0)
    there = (jnp.cumsum(groups, axis=-1) - groups)[None] + jnp.cumsum(taken, axis=0) - taken
    me = jax.lax.axis_index(EXPERT_AXIS)
    sent = Runs(here[me].ravel(), taken[me].ravel(), there[me].ravel())
    received = Runs(there[:, me].ravel(), taken[:, me].ravel(), here[:, me].ravel())
    mine = groups[me]
    at = jnp.arange(shards * share, dtype=jnp.int32)
    grouped = jnp.searchsorted(jnp.cumsum(mine), at, side='right').astype(jnp.int32)
    return Landed(sent, received, mine, grouped)


class TokenPairs(NamedTuple):
    """A combined exchange's pairs on one device (`_token_pairs`), each a token's slots on one shard, which
    its row reaches once and which are summed there into one row: `order` the slots sorted with each pair's
    lead (the token's first slot on the shard) first, peer by peer and in token order within a peer, every
    other slot past them, and `inverse` its inverse; at each sorted place, its pair's `peer` (the shards'
    count past the pairs), its place in the peer's run (`in_run`) and its `round`; where each peer's run
    starts (`base`); each slot's round, its pair's (`slot_round`, `[tokens, top_k]`), and its pair's place
    (`placed`); which slots lead their pairs (`lead`); and the rounds the device's pairs take (`taken`). A
    place past the pairs, and a dropped slot, are of the round past every one (`_token_pairs`'s `rounds`)."""

    order: jax.Array
    inverse: jax.Array
    peer: jax.Array
    in_run: jax.Array
    round: jax.Array
    base: jax.Array
    slot_round: jax.Array
    placed: jax.Array
    lead: jax.Array
    taken: jax.Array


def _token_pairs(experts: jax.Array, per_shard: int, shards: int, share: int, rounds: int) -> TokenPairs:
    """The pairs of a device's slots `experts` (`[tokens, top_k]`, a dropped slot's the sentinel past every
    expert) over `shards` shards of `per_shard` experts (`TokenPairs`), each in the round of its peer's slots
    in the pairs before it over `share`: a pair moves whole in one round, and a round's pairs to one peer are
    at most `share` tokens of at most `share` slots past the last one's first, in `rounds` rounds at most."""
    count, top_k = experts.shape
    slots = count * top_k
    # In 32 bits, a router's 16-bit ids times the tokens past 16.
    shard = jnp.minimum(experts // per_shard, shards).astype(jnp.int32)
    same = shard[:, :, None] == shard[:, None, :]
    first = jnp.argmax(same, axis=-1).astype(jnp.int32)
    lead = (first == jnp.arange(top_k, dtype=jnp.int32)) & (shard < shards)
    token = jnp.arange(count, dtype=jnp.int32)[:, None]
    places = jnp.arange(slots, dtype=jnp.int32)
    order = expert_order(jnp.where(lead, shard * count + token, shards * count + places.reshape(count, top_k))
                         .ravel(), shards * count + slots)
    inverse = _inverted(order)
    peer = jnp.where(lead, shard, shards).ravel()[order]
    held = jnp.bincount(peer, length=shards + 1)[:shards].astype(jnp.int32)
    base = jnp.cumsum(held) - held
    kept = jnp.minimum(peer, shards - 1)
    # Each pair's slots, and its peer's slots in the pairs before it: the peer's past its run's start.
    many = jnp.where(lead, jnp.sum(same, axis=-1), 0).astype(jnp.int32).ravel()[order]
    before = jnp.cumsum(many) - many
    paired = peer < shards
    start = before[jnp.minimum(base[kept], slots - 1)]
    round_ = jnp.where(paired, (before - start) // share, rounds).astype(jnp.int32)
    placed = inverse.reshape(count, top_k)[token, first]
    return TokenPairs(order, inverse, peer, places - base[kept], round_, base,
                  jnp.where(shard < shards, round_[placed], rounds), placed, lead,
                  jnp.max(jnp.where(paired, round_ + 1, 0)))
