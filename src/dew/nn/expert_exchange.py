"""Dew: a mixture of experts' exchange over its expert axis, each device's rows moved to the shards holding
their experts and back in XLA's ragged all-to-all (`_exchanged`, each run cut into the updates a GPU's
multiprocessors take, `exchange_updates`), each round of at most a balanced share a pair of devices
(`exchange_share`), landing grouped by expert (`_landed`), a combined exchange's by its tokens' pairs with
the shards they reach (`_token_pairs`), and, under a recipe quantizing each row on its own, the rows a call
takes no derivative of moved as their codes and scales (`Wired`); `dew.nn.moe`'s exchange dispatch runs
them."""

import functools
import inspect
import math
import types
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import Dtype
from jax._src import core as jax_core
from jax.core import ShapedArray, eval_jaxpr
from jax.custom_derivatives import zero_from_primal

from dew.mesh import EXPERT_AXIS

from .derivatives import Realization, Statement, bind
from .expert_routes import _inverted, expert_order
from .kernels import formats, generation, projections
from .programs import holes
from .sharding import varying_like

__all__ = ["exchange_share"]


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
    """`_exchanged` of rows moved as `recipe`'s quantization of them (`Wired`), `updates` updates a run: its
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
                         received, updates=updates)
        return output + wire_decoded(recipe, landed, output.shape[-1], output.dtype)

    def meaning(operand, payload, output, *runs):
        # The rows as they are, the codes and scales unread.
        del payload
        return _exchange(updates)(operand, output, *runs)

    return bind(Statement("test_a_wired_expert_exchange_holds_every_order", meaning=meaning),
                Realization(value, differentiated_meaning=True))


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


def _largest(first: tuple[jax.Array, ...], second: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return tuple(jnp.maximum(one, other) for one, other in zip(first, second, strict=True))


def _mx_landed_aval(landing_rows: int, depth: int) -> formats.MxFp8:
    """Abstract `MxFp8` operand for `landing_rows` landed rows of `depth` features (`wire_unpacked`)."""
    wire_width = depth + depth // formats.formats_of.MXFP8.depth
    return jax.eval_shape(lambda buf: wire_unpacked(buf, depth),
                          jax.ShapeDtypeStruct((landing_rows, wire_width), jnp.uint8))


def round_exchange(projected: Callable, send: jax.Array, leaves: list, wide: list,
                   sent: Runs, received: Runs, held_runs, *, landing_rows: int, updates: int | None,
                   return_into: jax.Array | None = None, slots: int = 0,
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
            sent, received, updates=updates)
        arrived = (wire_unpacked(landed, send.shape[-1]) if wire_mxfp8
                   else wire_decoded(wired_send.recipe, landed, send.shape[-1], send.dtype))
    else:
        arrived = _exchanged(send, jnp.zeros((landing_rows, send.shape[-1]), send.dtype), sent, received,
                             updates=updates)
    rows, observed = projected(arrived, leaves, wide, held_runs)
    target = jnp.zeros((slots, rows.shape[-1]), rows.dtype) if return_into is None else return_into
    returned = (_ragged(rows, target, received, sent, updates=updates) if wired_send is not None
                else _exchanged(rows, target, received, sent, updates=updates))
    return returned, observed


def _instance_children(node) -> list:
    """Child references of a non-builtin class instance (`__dict__`, slot descriptors, and class methods)."""
    owner = type(node)
    if owner.__module__ == "builtins":
        return []
    children = (list(vars(node).values())
                if any("__dict__" in base.__dict__ for base in owner.__mro__) else [])
    for base in owner.__mro__:
        if base.__module__ == "builtins":
            continue
        for member in base.__dict__.values():
            if isinstance(member, types.MemberDescriptorType):
                children.append(member.__get__(node, owner))
            elif isinstance(member, types.FunctionType):
                children.append(member)
    return children


def _node_children(node) -> list:
    """Direct child references of `node` scanned for live JAX tracers."""
    if isinstance(node, types.FunctionType):
        return [
            *inspect.getclosurevars(node).nonlocals.values(),
            *(node.__defaults__ or ()),
            *(node.__kwdefaults__ or {}).values(),
        ]
    if isinstance(node, types.MethodType):
        return [node.__func__, node.__self__]
    if isinstance(node, functools.partial):
        return [node.func, *node.args, *node.keywords.values()]
    if isinstance(node, dict):
        return list(node.values())
    if isinstance(node, (tuple, list)):
        return list(node)
    return _instance_children(node)


def _scan_live_tracers(root) -> tuple[list[jax.Array], dict[int, int], set[int]]:
    """Collect every live JAX `Tracer` reachable from callable `root` (across closures, defaults, partials,
    bound methods, containers, and non-builtin instances/methods) without tracing either exchange arm."""
    captured: list[jax.Array] = []
    slots: dict[int, int] = {}
    dirty: set[int] = set()
    seen: set[int] = set()

    def scan(node) -> bool:
        if isinstance(node, jax_core.Tracer):
            node_id = id(node)
            if node_id not in slots:
                slots[node_id] = len(captured)
                captured.append(node)
            dirty.add(node_id)
            return True
        if node is None or isinstance(
            node, (int, float, bool, str, bytes, type, types.ModuleType, types.CodeType, jax.Array)
        ):
            return False
        node_id = id(node)
        if node_id in seen:
            return node_id in dirty
        seen.add(node_id)
        found = False
        for child in _node_children(node):
            if scan(child):
                found = True
        if found:
            dirty.add(node_id)
        return found

    scan(root)
    return captured, slots, dirty


def _rebuild_with_tracers(node, values: tuple[jax.Array, ...], slots: dict[int, int],
                          dirty: set[int], memo):
    """Rebuild only the closure/container/instance paths in `dirty`, substituting `values[slots[id]]`."""
    node_id = id(node)
    if node_id in memo:
        return memo[node_id]
    if node_id in slots:
        return values[slots[node_id]]
    if node_id not in dirty:
        return node
    if isinstance(node, types.FunctionType):
        nonlocals = inspect.getclosurevars(node).nonlocals
        new_closure = (
            None if node.__closure__ is None else tuple(
                types.CellType(_rebuild_with_tracers(nonlocals[name], values, slots, dirty, memo))
                if name in nonlocals and id(nonlocals[name]) in dirty else cell
                for name, cell in zip(node.__code__.co_freevars, node.__closure__, strict=True)
            )
        )
        new_defaults = (
            None if node.__defaults__ is None
            else tuple(_rebuild_with_tracers(entry, values, slots, dirty, memo)
                       for entry in node.__defaults__)
        )
        rebound = types.FunctionType(node.__code__, node.__globals__, node.__name__,
                                     new_defaults, new_closure)
        if node.__kwdefaults__ is not None:
            rebound.__kwdefaults__ = {
                key: _rebuild_with_tracers(entry, values, slots, dirty, memo)
                for key, entry in node.__kwdefaults__.items()
            }
        memo[node_id] = rebound
        return rebound
    if isinstance(node, types.MethodType):
        rebound = types.MethodType(_rebuild_with_tracers(node.__func__, values, slots, dirty, memo),
                                   _rebuild_with_tracers(node.__self__, values, slots, dirty, memo))
        memo[node_id] = rebound
        return rebound
    if isinstance(node, functools.partial):
        rebound = functools.partial(
            _rebuild_with_tracers(node.func, values, slots, dirty, memo),
            *(_rebuild_with_tracers(entry, values, slots, dirty, memo) for entry in node.args),
            **{key: _rebuild_with_tracers(entry, values, slots, dirty, memo)
               for key, entry in node.keywords.items()},
        )
        memo[node_id] = rebound
        return rebound
    if isinstance(node, dict):
        rebound = {key: _rebuild_with_tracers(entry, values, slots, dirty, memo)
                   for key, entry in node.items()}
        memo[node_id] = rebound
        return rebound
    if isinstance(node, list):
        rebound = [_rebuild_with_tracers(entry, values, slots, dirty, memo) for entry in node]
        memo[node_id] = rebound
        return rebound
    if isinstance(node, tuple):
        entries = tuple(_rebuild_with_tracers(entry, values, slots, dirty, memo) for entry in node)
        rebound = type(node)(*entries) if "_fields" in type(node).__dict__ else entries
        memo[node_id] = rebound
        return rebound
    owner = type(node)
    rebound_methods: dict[str, types.FunctionType] = {}
    for base in reversed(owner.__mro__):
        if base.__module__ == "builtins":
            continue
        for name, member in base.__dict__.items():
            if isinstance(member, types.FunctionType) and id(member) in dirty:
                rebuilt_member = _rebuild_with_tracers(member, values, slots, dirty, memo)
                assert isinstance(rebuilt_member, types.FunctionType)
                rebound_methods[name] = rebuilt_member
    target_cls = type(owner.__name__, (owner,), rebound_methods) if rebound_methods else owner
    clone = object.__new__(target_cls)
    memo[node_id] = clone
    if any("__dict__" in base.__dict__ for base in owner.__mro__):
        clone.__dict__.update(
            {key: _rebuild_with_tracers(entry, values, slots, dirty, memo)
             for key, entry in vars(node).items()}
        )
    for base in owner.__mro__:
        if base.__module__ == "builtins":
            continue
        for member in base.__dict__.values():
            if isinstance(member, types.MemberDescriptorType):
                member.__set__(clone, _rebuild_with_tracers(member.__get__(node, owner), values, slots,
                                                            dirty, memo))
    return clone


def _lift_captured_tracers(
    projected: Callable,
) -> tuple[Callable[[tuple[jax.Array, ...]], Callable], tuple[jax.Array, ...]]:
    """Lift every live JAX `Tracer` closed over by `projected` into explicit `bind` operands and return
    `(rebind, captured)` so each binder arm specializes only itself with fresh tracers (rows 18801, 18808)."""
    captured, slots, dirty = _scan_live_tracers(projected)
    if not captured:
        return (lambda _values: projected), ()

    def rebind(values: tuple[jax.Array, ...]) -> Callable:
        rebuilt = _rebuild_with_tracers(projected, values, slots, dirty, {})
        assert callable(rebuilt)
        return rebuilt

    return rebind, tuple(captured)


def wired_round(projected: Callable, send: jax.Array,
                leaves: list, wide: list, sent: Runs, received: Runs, held_runs, *,
                landing_rows: int, slots: int, updates: int | None,
                wire: str, wire_dtype: Dtype | None = None, wire_mxfp8: bool = False
                ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Single-round wired exchange and projection (`moe._rounds`, rows 17821, 17855, 18808): lifts any live
    captured tracers of `projected` into `bind`'s explicit operands without tracing either arm ahead of time,
    so `value` runs only the wired arm and `meaning` runs only the plain arm."""
    rebind, captured = _lift_captured_tracers(projected)

    def value(send, leaves, wide, sent, received, held_runs, cur_captured):
        wired_send = wired_rows(wire, send if wire_dtype is None else send.astype(wire_dtype))
        return round_exchange(rebind(cur_captured), send, leaves, wide, sent, received, held_runs,
                              landing_rows=landing_rows, updates=updates, slots=slots,
                              wired_send=wired_send, wire_mxfp8=wire_mxfp8)

    def meaning(send, leaves, wide, sent, received, held_runs, cur_captured):
        return round_exchange(rebind(cur_captured), send, leaves, wide, sent, received, held_runs,
                              landing_rows=landing_rows, updates=updates, slots=slots)

    call = bind(Statement("test_a_wired_expert_exchange_holds_every_order", meaning=meaning),
                Realization(value, differentiated_meaning=True))
    return call(send, leaves, wide, sent, received, held_runs, captured)


def overflow_rounds(runs_of: Callable, projected: Callable, routed: Callable[[], jax.Array],
                    rounds: jax.Array, leaves: list, wide: list, *,
                    slots: int, landing_rows: int, most_rounds: int, share: int, updates: int | None,
                    wire: str | None = None, wire_dtype: Dtype | None = None,
                    wire_mxfp8: bool = False
                    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """An exchange's rounds (`moe._rounds`) folded into one total and largest magnitudes, as one bound loop
    over every round the routing takes (`0 .. rounds - 1`, of `most_rounds` it may take): lifts any live
    captured tracers of `projected` into `bind`'s explicit operands without tracing an inactive arm, so each
    binder arm specializes only itself and warmed `jax.grad(jax.jit(...))` differentiates custom projections
    cleanly (rows 17855, 17915, 18801, 18808)."""
    rebuilt, rebuilt_held, send_avals, _ = _staged(routed)
    runs, runs_held, runs_avals, runs_tree = _staged(runs_of, jax.ShapeDtypeStruct((), jnp.int32))
    runs_out = jax.tree.unflatten(runs_tree, runs_avals)
    send_aval = send_avals[0]
    assert isinstance(send_aval, ShapedArray)
    arrived_aval = send_aval.update(shape=(landing_rows, send_aval.shape[-1]))
    use_mxfp8 = wire == 'mxfp8' and wire_mxfp8
    rebind, captured = _lift_captured_tracers(projected)

    def output_avals(cur_captured, cur_leaves, cur_wide, *, use_mx: bool):
        in_aval = _mx_landed_aval(landing_rows, send_aval.shape[-1]) if use_mx else arrived_aval
        return jax.eval_shape(
            lambda cap, *rest: rebind(cap)(*rest),
            cur_captured, in_aval, cur_leaves, cur_wide, runs_out[2],
        )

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
            landing_rows=landing_rows, updates=updates, return_into=total,
            wired_send=wired_send, wire_mxfp8=use_mx)
        return returned, _largest(observed, more)

    def looped(rounds, leaves, wide, runs_held, cur_captured, rebuilt_held, *, use_wire: bool):
        cur_proj = rebind(cur_captured)
        send = rebuilt(rebuilt_held)
        wired_send = None if not use_wire or wire is None else wired_rows(
            wire, send if wire_dtype is None else send.astype(wire_dtype))
        use_mx = bool(wired_send is not None and use_mxfp8)
        rows_aval, observed_avals = output_avals(cur_captured, leaves, wide, use_mx=use_mx)

        def round_of(carry):
            index, total, observed = carry
            return index + 1, *folded(cur_proj, wired_send, index, total, observed, send, leaves, wide,
                                      runs_held)

        total, observed = initial_carry(send, rows_aval, observed_avals)
        _, total, observed = jax.lax.while_loop(lambda carry: carry[0] < rounds, round_of,
                                                (jnp.int32(0), total, observed))
        return total, observed

    def value(rounds, leaves, wide, runs_held, cur_captured, rebuilt_held):
        return looped(rounds, leaves, wide, runs_held, cur_captured, rebuilt_held, use_wire=True)

    def forward(*operands):
        return looped(*operands, use_wire=False), ()

    def meaning(rounds, leaves, wide, runs_held, cur_captured, rebuilt_held):
        cur_proj = rebind(cur_captured)
        send = rebuilt(rebuilt_held)
        rows_aval, observed_avals = output_avals(cur_captured, leaves, wide, use_mx=False)

        def round_at(index, carry):
            # Its rounds counted in 32 bits, as the staged runs read a round's start (`_staged`), x64 or not.
            index = jnp.asarray(index, jnp.int32)

            def taken(carry):
                total, observed = carry
                return folded(cur_proj, None, index, total, observed, send, leaves, wide, runs_held)

            return jax.lax.cond(index < rounds, taken, lambda carry: carry, carry)

        return jax.lax.fori_loop(0, most_rounds, round_at, initial_carry(send, rows_aval, observed_avals))

    stages = _Rounds(runs, rebind, rebuilt, landing_rows, share, updates)
    loop = bind(Statement("test_an_overflowing_expert_exchange_holds_every_order", meaning=meaning),
                Realization(value, forward=forward, pulled=functools.partial(_overflow_pulled, stages)))
    return loop(rounds, leaves, wide, runs_held, captured, rebuilt_held)


class _Rounds(NamedTuple):
    """An overflow loop's staged parts (`overflow_rounds`): a round's runs from its start, its rebinding
    projection factory, the sent rows rebuilt from the tokens, the landed rows' count, a round's share of
    rows and its updates a run."""

    runs: Callable
    rebind: Callable[[tuple[jax.Array, ...]], Callable]
    rebuilt: Callable
    landing_rows: int
    share: int
    updates: int | None


def _overflow_pulled(stages: _Rounds, saved, operands, cotangent, live) -> tuple:
    """`overflow_rounds`' reverse, a `while_loop` over all rounds `0 .. rounds - 1`: rebuilds `send` from
    the tokens (`stages.rebuilt`), sends each round's output cotangent back over its runs (`stages.runs`),
    pulls through `stages.rebind`, accumulates `d_send` and parameter/captured sums in fp32, and pulls
    `d_send` back into `rebuilt_held`."""
    del saved
    runs, rebind, rebuilt, landing_rows, share, updates = stages
    rounds, leaves, wide, runs_held, cur_captured, rebuilt_held = operands
    send, pull_send = jax.vjp(rebuilt, rebuilt_held)
    # A copy read through its master (`compute_read`) takes no derivative, its master's in its place.
    unread = jax.tree.map(lambda master: varying_like(jnp.zeros(master.shape, master.dtype), master), wide)
    given = (leaves, unread, cur_captured)
    copies = [jax.tree.map(lambda _, master=master: master is not None, leaf)
              for leaf, master in zip(leaves, wide, strict=True)]
    flags = (copies, jax.tree.map(lambda _: False, unread), jax.tree.map(lambda _: False, cur_captured))
    moves = [not read_through and jnp.issubdtype(jnp.result_type(leaf), jnp.inexact)
             for read_through, leaf in zip(jax.tree.leaves(flags), jax.tree.leaves(given), strict=True)]
    moving, fill = holes(given, moves)
    total_cotangent = cotangent[0]

    def round_of(carry):
        index, d_send, sums = carry
        sent, received, runs_read = runs(runs_held, index * share)
        arrived = _exchanged(send, jnp.zeros((landing_rows, send.shape[-1]), send.dtype), sent, received,
                             updates=updates)

        def projected_at(arrived, *values):
            cur_leaves, cur_wide, cur_cap = fill(values)
            return rebind(cur_cap)(arrived, cur_leaves, cur_wide, runs_read)[0]

        rows, pull = jax.vjp(projected_at, arrived, *moving)
        back = _ragged(total_cotangent, jnp.zeros_like(rows), sent, received, updates=updates)
        d_arrived, *each = pull(back)
        # The landed rows' cotangent sent back into the rows this round sent, which no other round wrote.
        d_send = _ragged(d_arrived.astype(d_send.dtype), d_send, received, sent, updates=updates)
        return index + 1, d_send, [summed + one for summed, one in zip(sums, each, strict=True)]

    # Each sum typed as its operand, as a round's pullback gives its share: a replicated operand's summed over
    # the devices by the pullback itself, each round once, and never again after the rounds, which counted
    # each device's share once a device; the sent rows' as they are.
    zeros = (varying_like(jnp.zeros(send.shape, send.dtype), send),
             [varying_like(jnp.zeros(leaf.shape, leaf.dtype), leaf) for leaf in moving])
    _, d_send, sums = jax.lax.while_loop(lambda carry: carry[0] < rounds, round_of,
                                         (jnp.int32(0), *zeros))
    _, formed = holes(jax.tree.map(zero_from_primal, given), moves)
    d_leaves, d_wide, d_captured = formed(sums)
    (d_rebuilt,) = pull_send(d_send)
    held_still = [jax.tree.map(zero_from_primal, operand) for operand in operands]
    cotangents = (held_still[0], d_leaves, d_wide, held_still[3], d_captured, d_rebuilt)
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
