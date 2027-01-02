"""Dew: a mixture of experts' exchange over its expert axis, each device's rows moved to the shards holding
their experts and back in XLA's ragged all-to-all (`_exchanged`), each round of at most a balanced
share a pair of devices
(`exchange_share`), landing grouped by expert (`_landed`), a combined exchange's by its tokens' pairs with
the shards they reach (`_token_pairs`), and, under a recipe quantizing each row on its own, the rows a call
takes no derivative of moved as their codes and scales (`Wired`); `dew.nn.moe`'s exchange dispatch runs
them."""

import functools
import json
import math
from collections.abc import Callable, Sequence
from typing import ClassVar, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax.typing import Dtype
from jax.core import ShapedArray, eval_jaxpr
from jax.custom_derivatives import zero_from_primal
from jax.experimental.xla_metadata import set_xla_metadata
from jax.sharding import PartitionSpec as P

from dew.mesh import LogicalAxes, batch_axes, logical_spec, mesh_axes, spec_axes, spec_partitions

from .derivatives import (
    Realization,
    Statement,
    bind,
    deferred_gradient_barrier,
    with_gradients_formed,
    zero_cotangent,
    zero_like,
)
from .expert_parameters import admitted_banks
from .expert_routes import EXPERT_DISPATCHES, ExpertOrder, expert_order
from .kernels import formats, generation, projections
from .kernels.outputs import OUTPUT_DIMS
from .programs import holes
from .sharding import placed_back, rows_over, varying_like

__all__ = ["exchange_share"]


@runtime_checkable
class MxFp8Only(Protocol):
    """An `AcceptsMxFp8` (`dew.nn.moe`) callback that takes carried `formats.MxFp8` rows alone, no raw rows:
    an inference callback no exchange differentiates, whose raw-row arm a forward wired exchange stages
    none of (`_stage_active_arm`); every other takes both."""

    mxfp8_only: ClassVar[bool]


def exchange_share(slots: int, shards: int) -> int:
    """The most rows one exchange round moves from a device of `slots` slots to one of `shards` shards
    (`_exchange_shard`, before what a capacity lets it keep): its balanced share. A shard's receiving buffer
    holds every sender's share once, and XLA keeps an exchange's buffers in the collectives' own memory, which
    a share past the balanced one (half again, so a run a token past it took one round) overflowed at an
    expert-parallel step's start. A pair's run past it takes further rounds of it."""
    return -(-slots // shards)


def rounds_taken[Rows: (int, jax.Array)](rows: Rows, share: int) -> Rows:
    """The exchange rounds `rows` rows a pair of devices sends take, `share` rows a round
    (`exchange_share`): the rounds a routing takes (its most rows a pair, traced) and the most it may take (a
    capacity's most rows, or every slot's) by one rule, so the loop over its rounds (`overflow_rounds`)
    states that most beside the rounds it takes."""
    return -(-rows // share)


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


def checked_dispatch(x: jax.Array, indices: jax.Array, input_weights: jax.Array | None,
                     initial: jax.Array | None, parameters, parameter_axes: Sequence[LogicalAxes], *,
                     num_experts: int, dispatch: str, combined: bool, wire: str | None) -> None:
    """Refuse an `expert_dispatch` its arguments do not describe: a wire no recipe names, a dispatch of no
    known kind, routing of other tokens or weights, a combine without weights, an initial term of no
    combined sum of these tokens, or a bank of `parameters` of other experts than its `num_experts`, or
    packed in a form or planes that describe none (`expert_parameters.admitted_banks`)."""
    admitted_banks(parameters, parameter_axes, num_experts)
    if wire is not None and wire not in WIRES:
        raise ValueError(f"an exchange's wire is a recipe of {WIRES}, whose quantization of a row is its "
                         f"own, got {wire!r}")
    if dispatch not in EXPERT_DISPATCHES:
        raise ValueError(f"dispatch must be one of {EXPERT_DISPATCHES}, got {dispatch!r}")
    if indices.shape[:-1] != x.shape[:-1] or (
            input_weights is not None and input_weights.shape != indices.shape):
        raise ValueError(f"routing {indices.shape} does not describe tokens {x.shape}")
    if combined and input_weights is None:
        raise ValueError("a combined dispatch sums each token's slots by their weights, `input_weights`")
    if initial is not None and (not combined or initial.shape[:-1] != x.shape[:-1]):
        raise ValueError(f"an initial term {initial.shape} starts a combined dispatch's sum of each of the "
                         f"tokens {x.shape} (`combined`)")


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


def wire_unpacked(payload: jax.Array, depth: int) -> formats.MxFp8:
    """Unpack an MXFP8 wire payload (`wired_rows('mxfp8', ...).payload`, `[rows, depth + depth // 32]` uint8)
    into typed `MxFp8(codes, scales)` without decoding to floating point (row 17855)."""
    codes = jax.lax.bitcast_convert_type(payload[:, :depth], jnp.float8_e4m3fn)
    scales = jax.lax.bitcast_convert_type(payload[:, depth:], jnp.float8_e8m0fnu)
    return formats.MxFp8(codes, scales)


def wire_decoded(recipe: str, payload: jax.Array, depth: int, dtype: Dtype) -> jax.Array:
    """Rows of `depth` values from their `recipe` quantization's bytes (`wired_rows`'s `payload`), each code
    times its scale in `dtype`: exact, an E4M3 code times a power of two being held by any float of eight
    exponent bits wherever it is normal there; a row of zero bytes zero."""
    if recipe == 'mxfp8':
        return wire_unpacked(payload, depth).decoded(dtype)
    codes = jax.lax.bitcast_convert_type(payload[:, :depth], jnp.float8_e4m3fn)
    held = payload[:, depth:]
    scales = jax.lax.bitcast_convert_type(held.reshape(held.shape[0], held.shape[1] // 4, 4), jnp.float32)
    blocks = codes.astype(jnp.float32).reshape(codes.shape[0], scales.shape[1], -1) * scales[..., None]
    return blocks.reshape(codes.shape).astype(dtype)


LANDED = {OUTPUT_DIMS: json.dumps([[[[0, 0]], [[0, 1]]]])}
"""What an exchange states of the rows it lands (`outputs.OUTPUT_DIMS`), on its own result, whose call's
operand 0 is the rows it sends: its buffer's rows are those rows (their leading axis, a row its width),
however its peers' runs fill them, so a step's forecast reads an expert's projections of them as the batch's
rows (`dew.training.keeping`), which the collective under it, stating nothing, lost."""


def _exchanged(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, *,
               axes: tuple[str, ...], wired: Wired | None = None) -> jax.Array:
    """`output` with `operand`'s `sent` runs exchanged into it over the exchange's `axes` (`moe`'s), each
    peer's `received` runs landing where they start here (`_ragged`). Its
    rows the exchange writes hold zeros in `output` (a fresh buffer, or one an earlier round of the exchange
    wrote elsewhere), so it is `output` plus the exchange into zeros (the meaning, `_exchange`): its reverse
    sends the cotangent's received runs back as they came over the held runs alone, with no exchange of their
    offsets and no mask of the rows written, and passes the cotangent to `output` whole. With `wired`, a call
    taking no derivative of it moves the operand's rows as their recipe's quantization (`Wired`, its bytes a
    row about half a bf16 row's), landing decoded; one differentiating it, as they are (`_wired_exchange`).
    Its rows landed are the operand's, as the exchange states of its result (`LANDED`)."""
    if wired is None:
        landed = _exchange(axes)(operand, output, *sent, *received)
    else:
        landed = _wired_exchange(wired.recipe, axes)(operand, wired.payload, output, *sent, *received)
    return jax.tree.map(lambda leaf: set_xla_metadata(leaf, **LANDED), landed)


@functools.cache
def _exchange(axes: tuple[str, ...]) -> Callable:
    """`_exchanged` over `axes`, bound with its reverse over the same runs."""
    def moved(operand, output, *runs):
        return _ragged(operand, output, Runs(*runs[:3]), Runs(*runs[3:]), axes=axes)

    def meaning(operand, output, *runs):
        return output + moved(operand, jnp.zeros_like(output), *runs)

    def pulled(saved, operands, cotangent, live):
        del saved
        operand, sent, received = operands[0], Runs(*operands[2:5]), Runs(*operands[5:])

        def cotangent_of(index: int):
            if index == 0:
                return _ragged(cotangent, jnp.zeros_like(operand), received, sent, axes=axes)
            return cotangent if index == 1 else zero_from_primal(operands[index])

        return tuple(cotangent_of(index) for index in live)

    return bind(Statement("test_an_expert_exchange_holds_every_order", meaning=meaning),
                Realization(moved, pulled=pulled))


@functools.cache
def _wired_exchange(recipe: str, axes: tuple[str, ...]) -> Callable:
    """`_exchanged` of rows moved as `recipe`'s quantization of them (`Wired`): its
    value, where no derivative is taken, the operand's quantized rows' bytes exchanged and decoded where they
    land (`wire_decoded`); where one is, its meaning's, the operand's own rows exchanged as they are
    (`_exchange`), every derivative of it, forward and reverse, the unwired exchange's (row 17670: a reverse
    law alone refused a forward-mode derivative of a wired dispatch). A recipe's weight gradient reads its
    product's rows as they are, quantized along the tokens (`projections.recipe_projection`), which no row's
    codes along its depth hold, so a differentiated exchange's every gradient is the unwired one's; its
    forward is as well, the recipe quantizing the landed rows to the codes the wire would move (`WIRES`)."""
    def value(operand, payload, output, *runs):
        del operand
        sent, received = Runs(*runs[:3]), Runs(*runs[3:])
        landed = _ragged(payload, jnp.zeros((output.shape[0], payload.shape[1]), payload.dtype), sent,
                         received, axes=axes)
        return output + wire_decoded(recipe, landed, output.shape[-1], output.dtype)

    def meaning(operand, payload, output, *runs):
        # The rows as they are, the codes and scales unread.
        del payload
        return _exchange(axes)(operand, output, *runs)

    return bind(Statement("test_a_wired_expert_exchange_holds_every_order", meaning=meaning),
                Realization(value, differentiated_meaning=True))


def _ragged(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, *,
            axes: tuple[str, ...]) -> jax.Array:
    """Transfer each run in one update. The GPU runtime parallelizes large copies across blocks
    from the input size. Splitting the offsets here would also split NCCL sends and receives,
    down to one message per scalar for short runs of slot positions and weights."""
    if generation.backend() == "cpu":
        return _blocked(operand, output, sent, received, axes)
    return jax.lax.ragged_all_to_all(operand, output, *sent, received.sizes, axis_name=axes)


def _blocked(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, axes: tuple[str, ...]
             ) -> jax.Array:
    """`_ragged` on a CPU: each peer's `sent` runs read back to back into one block of the operand's rows,
    the blocks moved in one all-to-all, and each peer's `received` runs written where they land here. A CPU's
    ragged all-to-all moves every run padded to the operand's rows (JAX's `_padded_ragged_all_to_all`), so a
    peer's runs move as one run of it does, however many they are (an exchange's pieces, `_landed`)."""
    peers, block = math.prod(map(jax.lax.axis_size, axes)), operand.shape[0]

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
    arrived = jax.lax.all_to_all(blocks, axes, 0, 0)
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


def landed_places(places: jax.Array | None, rows: int, landed: Landed, *,
                  axes: tuple[str, ...]) -> jax.Array | None:
    """Each of `rows` landed rows' place in the routed positions' order, `places` the sent rows' moved over
    `landed`'s pieces as the rows are (`dew.nn.expert_rules.placed_rows`); None where the rows carry none."""
    if places is None:
        return None
    return _ragged(places, jnp.zeros((rows,), places.dtype), landed.sent, landed.received, axes=axes)


def _landed(counts: jax.Array, start, share: int, base: jax.Array | None = None, *,
            axes: tuple[str, ...]) -> Landed:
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
    me = jax.lax.axis_index(axes)
    sent = Runs(here[me].ravel(), taken[me].ravel(), there[me].ravel())
    received = Runs(there[:, me].ravel(), taken[:, me].ravel(), here[:, me].ravel())
    mine = groups[me]
    at = jnp.arange(shards * share, dtype=jnp.int32)
    grouped = jnp.searchsorted(jnp.cumsum(mine), at, side='right', method='scan_unrolled').astype(jnp.int32)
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
    at most `min(tokens, share)` tokens of at most `share` slots past the last one's first, in `rounds`
    rounds at most. When `shards < top_k`, pair tables pack tightly to `[tokens, shards]` (`tokens * shards`
    rows) instead of `[tokens, top_k]`."""
    count, top_k = experts.shape
    # In 32 bits, a router's 16-bit ids times the tokens past 16.
    shard = jnp.minimum(experts // per_shard, shards).astype(jnp.int32)
    token = jnp.arange(count, dtype=jnp.int32)[:, None]
    if shards < top_k:
        pair_k = shards
        pair_slots = count * shards
        peer_ids = jnp.arange(shards, dtype=jnp.int32)
        per_pair = jnp.sum(shard[:, :, None] == peer_ids, axis=1, dtype=jnp.int32)
        lead = per_pair > 0
        places = jnp.arange(pair_slots, dtype=jnp.int32)
        key = jnp.where(lead, peer_ids * count + token, pair_slots + places.reshape(count, shards))
        key_limit = 2 * pair_slots
        slot_pair_col = jnp.minimum(shard, shards - 1)
    else:
        pair_k = top_k
        pair_slots = count * top_k
        same = shard[:, :, None] == shard[:, None, :]
        slot_pair_col = jnp.argmax(same, axis=-1).astype(jnp.int32)
        lead = (slot_pair_col == jnp.arange(top_k, dtype=jnp.int32)) & (shard < shards)
        per_pair = jnp.where(lead, jnp.sum(same, axis=-1), 0).astype(jnp.int32)
        places = jnp.arange(pair_slots, dtype=jnp.int32)
        key = jnp.where(lead, shard * count + token, shards * count + places.reshape(count, top_k))
        key_limit = shards * count + pair_slots
    held = expert_order(key.ravel(), key_limit)
    order, keys, inverse = held.slots, held.ids, held.inverse()
    # A pair's key is its shard's token, each other slot's past every shard's.
    peer = jnp.minimum(jax.lax.div(keys, jnp.asarray(count, keys.dtype)), shards)
    base, _ = ExpertOrder(order, peer).runs(shards)
    kept = jnp.minimum(peer, shards - 1)
    # Each pair's slots, and its peer's slots in the pairs before it: the peer's past its run's start.
    many = per_pair.ravel()[order]
    before = jnp.cumsum(many) - many
    paired = peer < shards
    start = before[jnp.minimum(base[kept], pair_slots - 1)]
    round_ = jnp.where(paired, (before - start) // share, rounds).astype(jnp.int32)
    placed = inverse.reshape(count, pair_k)[token, slot_pair_col]
    return TokenPairs(order, inverse, peer, places - base[kept], round_, base,
                      jnp.where(shard < shards, round_[placed], rounds), placed, lead,
                      jnp.max(jnp.where(paired, round_ + 1, 0)))


def _largest(first: tuple[jax.Array, ...], second: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return tuple(jnp.maximum(one, other) for one, other in zip(first, second, strict=True))


def _mx_landed_aval(landing_rows: int, depth: int, like_aval: ShapedArray | None = None) -> formats.MxFp8:
    """Abstract `MxFp8` operand for `landing_rows` landed rows of `depth` features (`wire_unpacked`)."""
    wire_width = depth + depth // formats.formats_of.MXFP8.depth
    buf_aval = (jax.ShapeDtypeStruct((landing_rows, wire_width), jnp.uint8) if like_aval is None
                else like_aval.update(shape=(landing_rows, wire_width), dtype=jnp.uint8))
    return jax.eval_shape(lambda buf: wire_unpacked(buf, depth), buf_aval)


def round_exchange(projected: Callable, send: jax.Array, leaves: list, wide: list,
                   sent: Runs, received: Runs, held_runs, *, landing_rows: int,
                   axes: tuple[str, ...], return_into: jax.Array | None = None, slots: int = 0,
                   wired_send: Wired | None = None, wire_mxfp8: bool = False
                   ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """One exchange round shared by plain single-round dispatch (`moe._rounds`, row 18770), `wired_round`,
    and `overflow_rounds`: sends rows into `landing_rows`, projects where they landed, and returns into
    `return_into` (or a fresh `[slots, width]` buffer when None). Under `wired_send` (the undifferentiated
    value path), moves packed codes and scales over `_ragged` and either unpacks typed `MxFp8` (`wire_mxfp8`,
    row 17855) or decodes (`wire_decoded`); otherwise exchanges plain rows through `_exchanged`."""
    if wired_send is not None:
        landed = _ragged(
            wired_send.payload,
            jnp.zeros((landing_rows, wired_send.payload.shape[1]), wired_send.payload.dtype),
            sent, received, axes=axes)
        arrived = (wire_unpacked(landed, send.shape[-1]) if wire_mxfp8
                   else wire_decoded(wired_send.recipe, landed, send.shape[-1], send.dtype))
    else:
        arrived = _exchanged(send, jnp.zeros((landing_rows, send.shape[-1]), send.dtype), sent, received,
                             axes=axes)
    rows, observed = projected(arrived, leaves, wide, held_runs)
    target = jnp.zeros((slots, rows.shape[-1]), rows.dtype) if return_into is None else return_into
    returned = (_ragged(rows, target, received, sent, axes=axes) if wired_send is not None
                else _exchanged(rows, target, received, sent, axes=axes))
    return returned, observed


def _is_differentiated(tree) -> bool:
    """Whether any leaf in `tree` is actively differentiated (`JVPTracer` or `LinearizeTracer`)."""
    from jax._src.interpreters import ad

    return any(isinstance(leaf, (ad.JVPTracer, ad.LinearizeTracer)) for leaf in jax.tree.leaves(tree))


def _stage_projected(projected: Callable, arrived_aval, leaves, wide, runs_aval):
    """Stage `projected` via JAX's `make_jaxpr` so every closed-over array or tracer read by this arm
    (closures, defaults, callable objects, or `ContextVar` bindings) is lifted into explicit `consts`
    without inspecting or cloning Python objects (row 18922)."""
    def _aval(leaf):
        return jax.typeof(leaf) if isinstance(leaf, jax.Array) else leaf

    return _staged(projected, arrived_aval, jax.tree.map(_aval, leaves),
                   jax.tree.map(_aval, wide), jax.tree.map(_aval, runs_aval))


def _stage_active_arm(projected: Callable, plain_aval, wired_aval, leaves, wide, runs_aval, *,
                      wire_mxfp8: bool, differentiated: bool, takes_rows: bool):
    """Stage the binder's arms, each read's captures lifted out as its operands (`_staged`, row 19144): a
    differentiated exchange, or one wiring no `MxFp8`, the raw-row arm alone; a forward wired one the typed
    `MxFp8` arm its value runs, and beside it the raw-row arm a derivative reads wherever the projection
    takes raw rows (`takes_rows`), so a `jax.grad(jax.jit(...))` differentiating it later reads that arm's
    captures as operands of this trace (row 18922), and never for an inference callback taking `MxFp8` rows
    alone (`MxFp8Only`), which no exchange differentiates."""
    if not wire_mxfp8 or differentiated:
        return _stage_projected(projected, plain_aval, leaves, wide, runs_aval), None
    staged_wired = _stage_projected(projected, wired_aval, leaves, wide, runs_aval)
    if takes_rows:
        return _stage_projected(projected, plain_aval, leaves, wide, runs_aval), staged_wired
    return None, staged_wired


def wired_round(projected: Callable, send: jax.Array,
                leaves: list, wide: list, sent: Runs, received: Runs, held_runs, *,
                landing_rows: int, slots: int, axes: tuple[str, ...],
                wire: str, wire_dtype: Dtype | None = None, wire_mxfp8: bool = False,
                takes_rows: bool = True) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Single-round wired exchange and projection (`moe._rounds`, rows 17821, 17855, 18808, 18922, 19144)
    over `axes`: stages captures for the active binder arm via `make_jaxpr` without tracing plain rows
    during typed-only MXFP8 inference."""
    send_aval = jax.typeof(send)
    plain_aval = send_aval.update(shape=(landing_rows, send.shape[-1]))
    wired_aval = _mx_landed_aval(landing_rows, send.shape[-1], send_aval) if wire_mxfp8 else None
    staged_plain, staged_wired = _stage_active_arm(
        projected, plain_aval, wired_aval, leaves, wide, held_runs,
        wire_mxfp8=wire_mxfp8, differentiated=_is_differentiated((send, leaves, wide)), takes_rows=takes_rows)
    plain_consts = [] if staged_plain is None else staged_plain[1]

    def value(send, leaves, wide, sent, received, held_runs, cur_plain):
        wired_send = wired_rows(wire, send if wire_dtype is None else send.astype(wire_dtype))
        if wire_mxfp8:
            cur_proj = (projected if staged_wired is None
                        else functools.partial(staged_wired[0], staged_wired[1]))
        else:
            assert staged_plain is not None
            cur_proj = functools.partial(staged_plain[0], cur_plain)
        return round_exchange(
            cur_proj, send, leaves, wide, sent, received, held_runs,
            landing_rows=landing_rows, axes=axes, slots=slots,
            wired_send=wired_send, wire_mxfp8=wire_mxfp8)

    def meaning(send, leaves, wide, sent, received, held_runs, cur_plain):
        cur_proj = projected if staged_plain is None else functools.partial(staged_plain[0], cur_plain)
        return round_exchange(
            cur_proj, send, leaves, wide, sent, received, held_runs,
            landing_rows=landing_rows, axes=axes, slots=slots)

    call = bind(Statement("test_a_wired_expert_exchange_holds_every_order", meaning=meaning),
                Realization(value, differentiated_meaning=True))
    return call(send, leaves, wide, sent, received, held_runs, plain_consts)


def overflow_rounds(runs_of: Callable, projected: Callable, routed: Callable[[], jax.Array],
                    rounds: jax.Array, leaves: list, wide: list, *,
                    slots: int, landing_rows: int, most_rounds: int, share: int,
                    axes: tuple[str, ...], wire: str | None = None, wire_dtype: Dtype | None = None,
                    wire_mxfp8: bool = False, takes_rows: bool = True
                    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """An exchange's rounds (`moe._rounds`) folded into one total and largest magnitudes, as one bound loop
    over every round the routing takes (`0 .. rounds - 1`, of `most_rounds` it may take, `rounds_taken`):
    stages captures for the active binder arm via `make_jaxpr` without tracing plain rows during typed-only
    MXFP8 inference (rows 17855, 17915, 18801, 18808, 18922, 19144). Its loop's condition, forward and back,
    states that most beside the rounds taken, which no value reaches past, so a step's FLOP count reads its
    rounds' work at that bound (`dew.telemetry.instrumentation._counted_trips`, `StepFlops.bounded`) where
    the rounds alone, data, left it none."""
    rebuilt, rebuilt_held, send_avals, _ = _staged(routed)
    runs, runs_held, runs_avals, runs_tree = _staged(runs_of, jax.ShapeDtypeStruct((), jnp.int32))
    runs_out = jax.tree.unflatten(runs_tree, runs_avals)
    send_aval = send_avals[0]
    assert isinstance(send_aval, ShapedArray)
    arrived_aval = send_aval.update(shape=(landing_rows, send_aval.shape[-1]))
    use_mxfp8 = wire == 'mxfp8' and wire_mxfp8
    wired_aval = _mx_landed_aval(landing_rows, send_aval.shape[-1], send_aval) if use_mxfp8 else None
    pre_staged_plain, pre_staged_wired = _stage_active_arm(
        projected, arrived_aval, wired_aval, leaves, wide, runs_out[2],
        wire_mxfp8=use_mxfp8, differentiated=_is_differentiated((rebuilt_held, leaves, wide)),
        takes_rows=takes_rows)
    plain_box: list = []
    if pre_staged_plain is not None:
        p_call, p_consts, p_out_avals, p_out_tree = pre_staged_plain
        plain_box.append((p_call, p_consts, *jax.tree.unflatten(p_out_tree, p_out_avals)))

    def get_plain():
        if not plain_box:
            call, consts, out_avals, out_tree = _stage_projected(
                projected, arrived_aval, leaves, wide, runs_out[2])
            plain_box.append((call, consts, *jax.tree.unflatten(out_tree, out_avals)))
        return plain_box[0]

    pre_plain = plain_box[0] if plain_box else None
    plain_consts = [] if pre_plain is None else pre_plain[1]

    def initial_carry(send: jax.Array, rows_aval, observed_avals):
        total = varying_like(jnp.zeros((slots, rows_aval.shape[-1]), rows_aval.dtype), send)
        observed = jax.tree.map(lambda aval: varying_like(jnp.zeros(aval.shape, aval.dtype), send),
                                observed_avals)
        return total, observed

    def folded(cur_proj: Callable, wired_send: Wired | None, index, total, observed, send, leaves, wide,
               runs_held):
        sent, received, runs_read = runs(runs_held, index * share)
        use_mx = wired_send is not None and use_mxfp8
        returned, more = round_exchange(
            cur_proj, send, leaves, wide, sent, received, runs_read,
            landing_rows=landing_rows, axes=axes, return_into=total,
            wired_send=wired_send, wire_mxfp8=use_mx)
        return returned, _largest(observed, more)

    def looped(rounds, leaves, wide, runs_held, cur_plain, rebuilt_held, *, use_wire: bool):
        if use_wire and use_mxfp8:
            staged_w = (pre_staged_wired if pre_staged_wired is not None
                        else _stage_projected(projected, wired_aval, leaves, wide, runs_out[2]))
            w_call, w_consts, w_out_avals, w_out_tree = staged_w
            cur_proj = functools.partial(w_call, w_consts)
            rows_aval, obs_avals = jax.tree.unflatten(w_out_tree, w_out_avals)
        else:
            p_call, p_consts, rows_aval, obs_avals = get_plain()
            cur_proj = functools.partial(p_call, p_consts if pre_plain is None else cur_plain)
        send = rebuilt(rebuilt_held)
        wired_send = None if not use_wire or wire is None else wired_rows(
            wire, send if wire_dtype is None else send.astype(wire_dtype))

        def round_of(carry):
            index, total, observed = carry
            return index + 1, *folded(cur_proj, wired_send, index, total, observed, send, leaves, wide,
                                      runs_held)

        total, observed = initial_carry(send, rows_aval, obs_avals)
        _, total, observed = jax.lax.while_loop(_within(rounds, most_rounds), round_of,
                                                (jnp.int32(0), total, observed))
        return total, observed

    def value(rounds, leaves, wide, runs_held, cur_plain, rebuilt_held):
        return looped(rounds, leaves, wide, runs_held, cur_plain, rebuilt_held, use_wire=True)

    def forward(*operands):
        return looped(*operands, use_wire=False), ()

    def meaning(rounds, leaves, wide, runs_held, cur_plain, rebuilt_held):
        p_call, p_consts, plain_rows_aval, plain_obs_avals = get_plain()
        cur_proj = functools.partial(p_call, p_consts if pre_plain is None else cur_plain)
        send = rebuilt(rebuilt_held)

        def round_at(index, carry):
            # Its rounds counted in 32 bits, as the staged runs read a round's start (`_staged`), x64 or not.
            index = jnp.asarray(index, jnp.int32)

            def taken(carry):
                total, observed = carry
                return folded(cur_proj, None, index, total, observed, send, leaves, wide, runs_held)

            return jax.lax.cond(index < rounds, taken, lambda carry: carry, carry)

        return jax.lax.fori_loop(0, most_rounds, round_at,
                                 initial_carry(send, plain_rows_aval, plain_obs_avals))

    def pulled(saved, operands, cotangent, live):
        p_call, p_consts, _, _ = get_plain()
        stages = _Rounds(runs, p_call, rebuilt, landing_rows, share, most_rounds, axes, pre_plain is None,
                         p_consts)
        return _overflow_pulled(stages, saved, operands, cotangent, live)

    loop = bind(Statement("test_an_overflowing_expert_exchange_holds_every_order", meaning=meaning),
                Realization(value, forward=forward, pulled=pulled))
    return loop(rounds, leaves, wide, runs_held, plain_consts, rebuilt_held)


def _within(rounds: jax.Array, most_rounds: int) -> Callable[[tuple], jax.Array]:
    """An overflow loop's condition (`overflow_rounds`, `_overflow_pulled`): its round below the `rounds` the
    routing takes and below the `most_rounds` it may take, which a FLOP count reads its trips by."""
    return lambda carry: (carry[0] < rounds) & (carry[0] < most_rounds)


class _Rounds(NamedTuple):
    """An overflow loop's staged parts (`overflow_rounds`): a round's runs from its start, its staged plain
    projection, the sent rows rebuilt from the tokens, the landed rows' count, a round's share of rows, the
    most rounds the routing may take, the exchange's axes, and whether plain captures were staged lazily."""

    runs: Callable
    plain_call: Callable
    rebuilt: Callable
    landing_rows: int
    share: int
    most_rounds: int
    axes: tuple[str, ...]
    lazy_plain: bool
    lazy_consts: list


def _overflow_pulled(stages: _Rounds, saved, operands, cotangent, live) -> tuple:
    """`overflow_rounds`' reverse, a `while_loop` over all rounds `0 .. rounds - 1`: rebuilds `send` from
    the tokens (`stages.rebuilt`), sends each round's output cotangent back over its runs (`stages.runs`),
    pulls through `stages.plain_call`, accumulates `d_send` and parameter/captured sums in fp32, and pulls
    `d_send` back into `rebuilt_held`."""
    del saved
    runs, plain_call, rebuilt, landing_rows, share, most_rounds, axes, lazy_plain, lazy_consts = stages
    rounds, leaves, wide, runs_held, cur_plain, rebuilt_held = operands
    # Saved a device apart (an unchecked `shard_map`'s residual), the count is made every device's again: a
    # compiler takes the exchanges of a loop whose condition it sees is the same on all of them.
    rounds = jax.lax.pmax(rounds, axes)
    active_plain = lazy_consts if lazy_plain else cur_plain
    send, pull_send = jax.vjp(rebuilt, rebuilt_held)
    # A copy read beside its master (`copies.WideCopy`) takes no derivative, its master's in its place.
    # Build dummy zero primals for `wide` inside `round_of` (never captured across `while_loop`) so DCE
    # eliminates them instead of materializing full fp32 zero banks outside the loop.
    copies = [jax.tree.map(lambda _, master=master: master is not None, leaf)
              for leaf, master in zip(leaves, wide, strict=True)]
    leaf_moves = [not read_through and jnp.issubdtype(jnp.result_type(leaf), jnp.inexact)
                  for read_through, leaf in zip(jax.tree.leaves(copies), jax.tree.leaves(leaves),
                                                strict=True)]
    wide_moves = [jnp.issubdtype(jnp.result_type(leaf), jnp.inexact) for leaf in jax.tree.leaves(wide)]
    plain_moves = [jnp.issubdtype(jnp.result_type(leaf), jnp.inexact)
                   for leaf in jax.tree.leaves(active_plain)]
    moving_leaves, fill_leaves = holes(leaves, leaf_moves)
    moving_wide_ref, fill_wide = holes(wide, wide_moves)
    moving_plain, fill_plain = holes(active_plain, plain_moves)
    n_leaves, n_wide = len(moving_leaves), len(moving_wide_ref)
    total_cotangent = cotangent[0]

    def round_of(carry):
        index, d_send, sums = carry
        sent, received, runs_read = runs(runs_held, index * share)
        arrived = _exchanged(send, jnp.zeros((landing_rows, send.shape[-1]), send.dtype), sent, received,
                             axes=axes)
        round_unread = [zero_like(m) for m in moving_wide_ref]

        def projected_at(arrived, *values):
            cur_leaves = fill_leaves(values[:n_leaves])
            cur_wide = fill_wide(values[n_leaves:n_leaves + n_wide])
            cur_cap = fill_plain(values[n_leaves + n_wide:])
            return plain_call(cur_cap, arrived, cur_leaves, cur_wide, runs_read)[0]

        # The round's kernel gradients added into the sums as Rime's kernel gradient forms them (fp32 over
        # the widened matrices, `copies.WideCopy`), its accumulation the launch's own, no barrier between
        # them (`deferred_gradient_barrier`); the sums and the sent rows' cotangent leave together after.
        with deferred_gradient_barrier():
            rows, pull = jax.vjp(projected_at, arrived, *moving_leaves, *round_unread, *moving_plain)
            back = _ragged(total_cotangent, jnp.zeros_like(rows), sent, received, axes=axes)
            d_arrived, *each = pull(back)
        # The landed rows' cotangent sent back into the rows this round sent, which no other round wrote.
        d_send = _ragged(d_arrived.astype(d_send.dtype), d_send, received, sent, axes=axes)
        d_send, sums = with_gradients_formed(d_send, [summed + one for summed, one in zip(sums, each,
                                                                                          strict=True)])
        return index + 1, d_send, sums

    # Each sum typed as its operand, as a round's pullback gives its share: a replicated operand's summed over
    # the devices by the pullback itself, each round once, and never again after the rounds, which counted
    # each device's share once a device; the sent rows' as they are.
    zeros = (zero_cotangent(send),
             [zero_cotangent(leaf) for leaf in (*moving_leaves, *moving_wide_ref, *moving_plain)])
    _, d_send, sums = jax.lax.while_loop(_within(rounds, most_rounds), round_of, (jnp.int32(0), *zeros))
    _, formed_leaves = holes(jax.tree.map(zero_from_primal, leaves), leaf_moves)
    _, formed_wide = holes(jax.tree.map(zero_from_primal, wide), wide_moves)
    _, formed_plain = holes(jax.tree.map(zero_from_primal, active_plain), plain_moves)
    d_leaves = formed_leaves(sums[:n_leaves])
    d_wide = formed_wide(sums[n_leaves:n_leaves + n_wide])
    d_plain = formed_plain(sums[n_leaves + n_wide:])
    (d_rebuilt,) = pull_send(d_send)
    held_still = [jax.tree.map(zero_from_primal, operand) for operand in operands]
    cotangents = (held_still[0], d_leaves, d_wide, held_still[3],
                  held_still[4] if lazy_plain else d_plain, d_rebuilt)
    flat = jax.tree.leaves(cotangents)
    return tuple(flat[index] for index in live)


def _staged(function: Callable, *example):
    """`function` traced once at `example`'s types (`jax.make_jaxpr`), every value of the enclosing trace it
    reads beside its arguments held out as an operand: `(call(held, *arguments), held, out_avals, out_tree)`,
    so a custom rule taking `held` among its operands reads none of them by closure (a reverse closing over a
    value of an enclosing trace leaks it, `overflow_rounds`)."""
    closed, shape = jax.make_jaxpr(function, return_shape=True)(*example)
    structure = jax.tree.structure(shape)

    def call(held, *arguments):
        return jax.tree.unflatten(structure, eval_jaxpr(closed.jaxpr, held, *jax.tree.leaves(arguments)))

    return call, list(closed.consts), tuple(closed.out_avals), structure


type Rows = tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]
"""An exchange's operands: its tokens, their routes, their input weights and their initial term."""


class ExchangeRows(NamedTuple):
    """A dispatch's rows as its map takes them (`exchanged_rows`): its operands, its tokens' and routes' specs
    as its map splits them (`mapped`) and as the rules place its `rows` unpadded (`outward`), the exchange
    axes its rows spread over beside the rules' (`spread`), and its padding's layout (`laid_out`): `shards`
    leading shards, each taking `taken` rows in turn padded to `held`."""

    operands: Rows
    mapped: tuple[P, P]
    outward: tuple[P, P]
    spread: tuple[str, ...]
    rows: int
    shards: int
    taken: int
    held: int

    def back(self, projected: jax.Array, *, routed: bool) -> jax.Array:
        """The map's output `projected`, the tokens' (each route's where `routed`), at the unpadded rows as
        the rules place them (`outward`): rows laid where they lie placed so, each shard's padding cut there
        (the rules place the rows as they did the padded ones, the two extents one); a padding past the rows
        cut where a split legal at both extents places them (`_split_at_both`), then placed so, as the rules
        may place the rows over other axes than the padded rows'; as it is where the map took the rows as
        given."""
        if not self.spread and self.shards * self.held == self.rows:
            return projected
        outward = P(*self.outward[1], None) if routed else self.outward[0]
        if self.shards * self.taken != self.rows:
            return placed_back(outward, placed_back(_split_at_both(outward, projected.shape[0]),
                                                    projected)[:self.rows])
        projected = placed_back(outward, projected)
        cut = projected.reshape(self.shards, self.held, *projected.shape[1:])[:, :self.taken]
        return cut.reshape(self.rows, *projected.shape[1:])

    def lay(self, operand: jax.Array) -> jax.Array:
        """`operand`, rows as the dispatch's, laid out as the map takes them (`laid_out`), its padding
        zero."""
        return _laid(operand, self.shards, self.taken, self.held)


def _split_at_both(spec: P, extent: int) -> P:
    """`spec` splitting rows it divides with its rows' leading axes kept in turn while they divide `extent`
    too, the rest whole there: a split legal at both extents, which `spec` refines."""
    mesh = jax.sharding.get_abstract_mesh()
    leading, *rest = spec_partitions(spec, 1)
    kept: list[str] = []
    for axis in mesh_axes(leading):
        if extent % (math.prod(mesh.shape[each] for each in kept) * mesh.shape[axis]):
            break
        kept.append(axis)
    return P(tuple(kept) if len(kept) > 1 else next(iter(kept), None), *rest)


def exchanged_rows(operands: Rows, positions: tuple[str, ...], axes: tuple[str, ...] | None,
                   sentinel: int) -> ExchangeRows:
    """A dispatch's rows (`moe._dispatched`, `ExchangeRows`): where it exchanges over `axes` (None where it
    does not), split over every axis `activation_batch` takes, and also over each of `axes` the tokens lie
    whole over (a layout keeping the activations whole beside experts split), so no two devices send one row.
    Both splits' extents are derived first and the rows laid out once (`laid_out`), their padding to the
    `sentinel`: each shard's rows padded where they lie where the rows split evenly over the batch's shards
    (as an Explicit split lays them), else the padding past the rows. Tokens a layout splits over an exchange
    axis on any dimension (a long sequence's length) spread over none (row 19573)."""
    x, indices = operands[:2]
    rows = x.shape[0]
    mesh = jax.sharding.get_abstract_mesh()

    def specs(count: int) -> tuple[P, P]:
        return (logical_spec((*positions, 'activation_embed'), (count, *x.shape[1:])),
                logical_spec((*positions, None), (count, *indices.shape[1:])))

    outward = specs(rows)
    if axes is None:
        return ExchangeRows(operands, outward, outward, (), rows, 1, rows, rows)
    share = math.prod(mesh.shape[axis] for axis in batch_axes(mesh))
    padded = -(-rows // share) * share
    placed = specs(padded)
    spread = tuple(axis for axis in axes if axis not in spec_axes(placed[0]))
    shards = math.prod(mesh.shape[axis] for axis in mesh_axes(spec_partitions(placed[0], 1)[0]))
    spreads = math.prod(mesh.shape[axis] for axis in spread)
    held = -(-(padded // shards) // spreads) * spreads
    taken = padded // shards if padded == rows else held
    mapped = (rows_over(placed[0], spread), rows_over(placed[1], spread))
    return ExchangeRows(laid_out(operands, shards, taken, held, sentinel), mapped, outward, spread, rows,
                        shards, taken, held)


def laid_out(operands: Rows, shards: int, taken: int, held: int, sentinel: int) -> Rows:
    """`operands` whose rows lie in `shards` leading shards, each taking `taken` rows in turn, padded once to
    `held` a shard (`ExchangeRows`), its routes' padding to the `sentinel`: past the rows where they fill no
    `shards` of `taken` (each shard then taking `held`), else each shard's where it lies, so none moves."""
    x, indices, input_weights, initial = operands
    return (_laid(x, shards, taken, held), _laid(indices, shards, taken, held, sentinel),
            None if input_weights is None else _laid(input_weights, shards, taken, held),
            None if initial is None else _laid(initial, shards, taken, held))


def _laid(operand: jax.Array, shards: int, taken: int, held: int, value: int = 0) -> jax.Array:
    """One of `laid_out`'s operands laid out, its padding `value`."""
    rows, tail = operand.shape[0], ((0, 0),) * (operand.ndim - 1)
    if rows < shards * taken:
        return jnp.pad(operand, ((0, shards * taken - rows), *tail), constant_values=value)
    if held == taken:
        return operand
    grid = operand.reshape(shards, taken, *operand.shape[1:])
    return jnp.pad(grid, ((0, 0), (0, held - taken), *tail),
                   constant_values=value).reshape(shards * held, *operand.shape[1:])
