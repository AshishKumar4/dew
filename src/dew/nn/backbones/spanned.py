"""Dew: a later residual-read pass's sub-blocks, one period of a looped block's layers repeated, run as one
scan whose reverse holds each sub-block's offset once (`spanned_run`); a first pass's, which read none, and
a plain run's in a pass the loop recomputes (`recomputed_pass`) run so too, their endpoints alone kept.

Each sub-block reads the stream's fixed sources and the pass's finished sub-blocks' offsets
(`SpanState.finished`, `[blocks, ...]`), which the scan carries. JAX's reverse of a scan keeps what each
iteration's derivative reads of it, every source at each iteration: n times n sources of a pass of n
sub-blocks, and the carried offsets copied at each write. Here the span yields each sub-block's endpoint, its
output stream, and keeps those alone, named (`SPANNED_ENDPOINTS`) so an enclosing checkpoint keeps them
too and runs the span's forward once (its realization unnested); the stream each sub-block opened at, the
pass's finished offsets and its written ones are the endpoints' differences, formed outside it
(`_opened`). The reverse walks back from the last sub-block: each one's finished offsets are the final ones
before its own slot and the initial ones from it, each slot written by its own sub-block alone, so they are
rebuilt exactly; its derivative is its own, recomputed (`jax.vjp`), as a full rung recomputes a layer; and
the finished offsets' cotangents gather in one buffer the walk writes in place, each slot's reaching its own
sub-block's output, and the initial buffer's the slots read before they are written. Its forward mode and
every order above the first are the plain scan's (`Statement`'s meaning)."""

import contextvars
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import zero_from_primal
from jax.dtypes import float0

from dew import _cache

from ..attention_residuals import SpanCarry, SpanReads, SpanState, span_reading
from ..derivatives import Realization, Statement, bind
from ..programs import holes
from ..protocols import fixed_remat
from ..scoped import applied_in_scope, row_streams
from ..sharding import scanned_run, with_stacked_axes, with_unstacked_axes
from .decoder_block import RematPolicy, Rematted, SpanPhase, scanned_remat, span_phase

SPANNED_ENDPOINTS = "spanned_endpoints"
"""The name a spanned pass's endpoints and sows take (`spanned_run`): what its reverse reads, which a
checkpoint over the pass keeps (`recomputed_pass`) in place of running its sub-blocks again before the
reverse recomputes each one."""

_RECOMPUTED = _cache.outside_pricing(
    contextvars.ContextVar("dew.nn.backbones.spanned: a recomputed pass", default=False))
"""Whether a loop's checkpoint over its pass (`recomputed_pass`) holds the span being traced: its reverse
then recomputes each sub-block from the kept endpoints, whatever its run's rung keeps (`spanned_run`). Held
in the trace's key and read by no kernel's price (`_cache.outside_pricing`), as
`decoder_block._SCANNED_REMAT`."""


def recomputed_pass[**Given, Value](function: Callable[Given, Value],
                                    model: nn.Module | None = None) -> Callable[Given, Value]:
    """A loop's pass `function` (a Flax module function) checkpointed whole whatever the rung
    (`fixed_remat`), its backward recomputing it but for its spans' endpoints and sows
    (`SPANNED_ENDPOINTS`), which it keeps, in pinned host memory where `model`'s rung offloads residuals
    (`offloads`), on the device otherwise: a pass kept nothing, and its backward ran every span's
    sub-blocks forward once more before each span's reverse recomputed them a sub-block at a time."""
    @functools.wraps(function)
    def recomputed(*args: Given.args, **kwargs: Given.kwargs) -> Value:
        token = _RECOMPUTED.set(True)
        try:
            return function(*args, **kwargs)
        finally:
            _RECOMPUTED.reset(token)

    kept = (jax.checkpoint_policies.save_and_offload_only_these_names(
                names_which_can_be_saved=(), names_which_can_be_offloaded=(SPANNED_ENDPOINTS,),
                offload_src="device", offload_dst="pinned_host")
            if model is not None and offloads(model)
            else jax.checkpoint_policies.save_only_these_names(SPANNED_ENDPOINTS))
    return nn.remat(fixed_remat(recomputed), policy=kept)


def offloads(model: nn.Module) -> bool:
    """Whether `model`'s rung offloads residuals to the host (`RematPolicy.offload`; a DiT's or a fallback's
    remat choice names none), so a pass its loop recomputes offloads its spans' endpoints too
    (`recomputed_pass`)."""
    return isinstance(model, Rematted) and isinstance(model.remat, RematPolicy) and bool(model.remat.offload)


def in_recomputed_pass() -> bool:
    """Whether a loop's checkpoint over its pass holds the run being traced (`recomputed_pass`), which keeps
    a span's endpoints alone: a run there spans its sub-blocks whatever it reads (`spanned_run`)."""
    return _RECOMPUTED.get()


def spanned_run(run: nn.Module, carry: SpanCarry | jax.Array, bank: SpanReads | None, rows, *,
                attention_metadata, first: int, period: int,
                kept: tuple[str, ...] | None = None) -> SpanCarry | jax.Array:
    """`carry`'s stream through `run`'s repeats of its `period` of layers from `first`, each a sub-block,
    as the run's scan steps them (`decoder_stack._scanned_runs`), bound with the write-once reverse (the
    module's docstring): a later residual-read pass's sub-blocks each reading `bank`'s reads over the pass's
    finished offsets at its row of `rows` (`SpanReads.reading`); a first pass's (`bank.parameters` None)
    and a plain run's in a pass the loop recomputes (`bank` None, `carry` its stream alone) reading none.
    It returns the stream past the last sub-block, beside the state past it where `carry` holds one, each
    sub-block's offset written in the state's dtypes (`SpanState.closed`'s). Under a rung saying so
    (`RematPolicy.spanned_local`), the reverse recomputes each sub-block outside its layers' checkpoint, as
    the forward keeping the endpoints alone runs it (`decoder_block.span_phase`). What the layers sow is
    stacked on the run's iteration axis, as the run's scan stacks it, a box its module made naming that axis
    none (`with_stacked_axes`), and each sub-block reads its row of the stacked parameters and collections, a
    box's names its row's (`with_unstacked_axes`), as Flax's scan of the run cuts them (row 16971).
    The reverse reaches every operand a sub-block's derivative moves: what it sows takes its own cotangent
    (a router's scores a balance loss reads), and the metadata's floats (a cross-attention's context) sum
    theirs over the sub-blocks; what the model's own context holds for its layers (`_cache.ambient`: its
    routers' pass weights) enters beside the reads' row weights, an operand. Outside a pass the loop
    recomputes (`recomputed_pass`), each sub-block's forward keeps its derivative's residuals as the run's
    rung keeps a layer's, its pullback the reverse's, and no sub-block runs again (rows 16972, 17070): under
    none, or one recomputing named residuals itself, a checkpoint of the sub-block keeps `kept`, the
    residuals a run that recomputes nothing keeps (`decoder_stack._kept_without_a_rung`), None under any
    other rung; under a rung keeping named residuals, its layers' own checkpoints keep them, on device or
    offloaded, where its sub-blocks read no finished offsets, a later evaluation's keeping its endpoints
    alone, as their pullbacks would hold the pass's every offset a sub-block (row 16804)."""
    held = run.variables
    weights = with_unstacked_axes(held["params"], 1)
    others = with_unstacked_axes({name: tree for name, tree in held.items() if name != "params"}, 1)
    count = jax.tree.leaves(weights)[0].shape[0]
    path = run.path
    stream, state = (carry.stream, carry.state) if isinstance(carry, SpanCarry) else (carry, None)
    # A later evaluation's sub-blocks read the stream's fixed sources and the pass's finished offsets at their
    # rows (`reading`); a first pass's and a plain run's read none.
    initial = None if state is None else state.finished
    reading = None if initial is None else bank
    fixed, read_weights = ((), None) if reading is None else (reading.fixed, reading.weights)
    rows = None if reading is None else rows
    arrays, metadata_of = holes(attention_metadata, lambda leaf: isinstance(leaf, jax.Array | np.ndarray))
    # The metadata a sub-block reads that a derivative moves (a cross-attention's context).
    moving = tuple(place for place, leaf in enumerate(arrays) if _differentiable(leaf))
    # Where each sub-block's forward keeps its pullback (the docstring's last sentence; rows 16804, 17070).
    pulled = not _RECOMPUTED.get() and (kept is not None or initial is None)
    policy = jax.checkpoint_policies.save_only_these_names(*kept) if pulled and kept is not None else None

    def sub_block(apply, index, others_i, rng_i, metadata, weights_i, row_i, opened, finished, fixed,
                  weighing, read):
        # A sub-block of what its derivative moves: its weights, its row, the stream it opens at, the finished
        # offsets, the fixed sources, the rows' weights and the metadata's moving leaves (`read`). The reads'
        # row weights and what the model's own context holds for its layers (`_cache.ambient`) are operands
        # both, so a sub-block the reverse recomputes after that context closed reads them as it did.
        row_weights, held = weighing
        reads = (None if reading is None
                 else span_reading(reading, fixed, row_weights, opened, finished, index, row_i))
        given = list(metadata)
        for place, leaf in zip(moving, read, strict=True):
            given[place] = leaf
        # Applied over its own row in the run's own scope (`applied_in_scope`), at its layers (`scanned_run`),
        # as `decoder_stack._updated_in_backward` applies a run's layer.
        with scanned_remat(), scanned_run(path, first, period), _cache.ambient_as(held):
            return apply({"params": weights_i, **others_i}, rng_i, opened, train=True, decode=False,
                         kv_store=None, per_layer_input=None, attention_metadata=metadata_of(given),
                         prior_bank=reads)

    rngs = row_streams(run, count)

    def spanning(apply):
        row = functools.partial(sub_block, apply)
        if policy is not None:
            row = jax.checkpoint(fixed_remat(row), policy=policy, prevent_cse=False)

        def scanned(weights, others, rngs, rows, stream, initial, fixed, row_weights, metadata, hoisted, held,
                    *, pulled: bool):
            # Each sub-block's endpoint and sows, a row each, by the staged program over what it closes over
            # (`hoisted`), and where `pulled` its pullback, theirs among its cotangents.
            def step(carried, xs):
                opened, finished = carried
                index, weights_i, others_i, rng_i, row_i = xs
                run_i = functools.partial(_row_of(program), index, others_i, rng_i, metadata)
                read = [metadata[place] for place in moving]
                operands = (weights_i, row_i, opened, finished, fixed, row_weights, read, hoisted)
                (out, sown), pull = jax.vjp(run_i, *operands) if pulled else (run_i(*operands), None)
                if finished is not None:
                    finished = jax.lax.dynamic_update_index_in_dim(
                        finished, (out - opened).astype(finished.dtype), index, 0)
                return (out, finished), (out, sown, pull)

            return jax.lax.scan(step, (stream, initial),
                                (jnp.arange(count, dtype=jnp.int32), weights, others, rngs, rows))[1]

        def value(*given):
            endpoints, sown, _ = scanned(*given, pulled=False)
            return endpoints, sown

        def forward(*given):
            # The endpoints, the reverse's residual, and the sows, named for a checkpoint over the pass;
            # beside them, where the run keeps its sub-blocks' residuals, each one's pullback.
            endpoints, sown, pulls = scanned(*given, pulled=pulled)
            endpoints, sown = checkpoint_name((endpoints, sown), SPANNED_ENDPOINTS)
            return (endpoints, sown), (endpoints, pulls)

        operands = (weights, others, rngs, rows, stream, initial, fixed, (read_weights, _cache.ambient()))
        # The sub-block's program, staged in the forward's context, and the values it closes over that a
        # derivative moves (an interceptor's trainable coefficient), operands of the span's rule each: one
        # keeping its pullbacks, or where the reverse recomputes it, the forward's and the replay's apart
        # (`span_phase`, row 17115's review), each its own values beside it.
        staged = functools.partial(_staged, row, operands, arrays, moving)
        program, hoisted = staged(phase=None if pulled else 'forward')
        replay, held = (program, hoisted) if pulled else staged(phase='replay')
        reverse = functools.partial(_pulled, _row_of(replay), count, moving)
        spanned = bind(
            Statement("test_a_residual_read_pass_holds_every_order_through_its_span", meaning=value),
            Realization(value, forward=forward, nested=False, pulled=reverse))
        return spanned(*operands, arrays, list(hoisted), list(held))

    endpoints, sown = applied_in_scope(run, spanning)
    for name, tree in with_stacked_axes(sown, 1).items():
        for key, subtree in tree.items():
            run.put_variable(name, key, subtree)
    return endpoints[-1] if state is None else _closed(stream, state, endpoints)


def _staged(row: Callable, operands: tuple, metadata: list, moving: tuple[int, ...], *,
            phase: SpanPhase | None) -> tuple[Callable, list]:
    """The program of a span's sub-block `row` that its reverse recomputes (`_pulled`), staged where the
    forward calls it (`jax.closure_convert`) over the first of the span's stacked `operands` (its weights,
    collections, streams and rows; its stream, initial offsets, fixed sources and row weights whole), in the
    forward's own context: the method interceptors installed around the call and a quantization's hooks (a
    direct `qwix.quantize_model`'s, installed for the model's call alone), which a reverse run after that call
    returned no longer meets (row 17115's review); in a `phase` of a span whose reverse recomputes it, its
    layers outside their checkpoint where their rung says so (`span_phase`). The program, and the values it
    closes over that a derivative moves, which the span's rule takes as operands, their cotangents its own."""
    weights, others, rngs, rows, stream, initial, fixed, row_weights = operands
    first = functools.partial(jax.tree.map, lambda leaf: leaf[0])
    return jax.closure_convert(row if phase is None else _in_phase(row, phase), jnp.zeros((), jnp.int32),
                               first(others), first(rngs), metadata, first(weights), first(rows), stream,
                               initial, fixed, row_weights, [metadata[place] for place in moving])


def _in_phase(row: Callable, phase: SpanPhase) -> Callable:
    """`row` traced in `phase` (`span_phase`), a callable of its own: closure conversion caches a staged
    program by its callable and operands, not by the phase around it, so the forward's and the replay's
    each stage apart (row 17115's review: the replay took the forward's program)."""
    def phased(*given):
        with span_phase(phase):
            return row(*given)
    return phased


def _row_of(program: Callable) -> Callable:
    """A staged sub-block program (`_staged`) as one call `(index, others, rng, metadata, weights, row,
    opened, finished, fixed, row_weights, read, hoisted)`, what it closes over its last operand."""
    def row(*given):
        *head, hoisted = given
        return program(*head, *hoisted)
    return row


def _closed(stream: jax.Array, state: SpanState, endpoints: jax.Array) -> SpanCarry:
    """The carry past a span's last sub-block, from the `stream` it opened at and its sub-blocks' `endpoints`:
    each sub-block's offset written in `state`'s dtypes, the finished ones where `state` reads them."""
    last, opened = endpoints[-1], _opened(stream, endpoints)
    finished = None if state.finished is None else (endpoints - opened).astype(state.finished.dtype)
    written = endpoints.astype(state.written.dtype) - opened.astype(state.written.dtype)
    return SpanCarry(last, SpanState(last, finished, written, jnp.asarray(endpoints.shape[0], jnp.int32)))


def _opened(stream: jax.Array, endpoints: jax.Array) -> jax.Array:
    """The stream each sub-block opened at, `[blocks, ...]`: the pass's `stream`, then each endpoint but the
    last; each sub-block's finished offset its endpoint less it (`spanned_run`'s, its reverse's)."""
    return jnp.concatenate([stream[None], endpoints[:-1]], axis=0)


def _pulled(replayed, count: int, moving: tuple[int, ...], saved, operands, cotangent, live) -> tuple:
    """`spanned_run`'s reverse over its `count` sub-blocks, each one's derivative its saved pullback, or its
    sub-block recomputed by the replay the forward staged (`replayed`, `_row_of`: the module's docstring),
    what the program it pulls back closes over (`hoisted`, the forward's, or `held`, the replay's) an
    operand whose cotangent sums over the sub-blocks: every live operand's cotangent, its leaves in the
    operands' order. A span reading no finished offsets (`initial` None: a first pass's, a plain run's)
    passes no cotangent through them."""
    endpoints, pulls = saved
    weights, others, rngs, rows, stream, initial, fixed, row_weights, metadata, own, held = operands
    # The values the pullbacks close over: the saved ones', the forward's; the replay's, its own.
    hoisted = held if pulls is None else own
    d_endpoints, d_sown = cotangent
    sdt = stream.dtype
    opened_all = _opened(stream, endpoints)
    final = None if initial is None else (endpoints - opened_all).astype(initial.dtype)
    slot = None if final is None else jnp.arange(count).reshape(-1, *(1,) * (final.ndim - 1))
    # What its sub-blocks sow each its own cotangent: an integer's a zero of its row's shape, which no scan
    # carries (a placeholder in its place).
    inert = jax.tree.map(lambda leaf: None if _differentiable(leaf) else np.zeros(leaf.shape[1:], float0),
                         d_sown)
    d_sown = jax.tree.map(
        lambda leaf: leaf if _differentiable(leaf) else jnp.zeros((count,), jnp.float32), d_sown)

    def back(carried, xs):
        d_out, d_finished, d_initial, d_fixed, d_row_weights, d_moving, d_hoisted = carried
        index, weights_i, others_i, rng_i, row_i, opened, d_endpoint, d_sown_i, pull = xs
        before = None if slot is None else slot < index
        if pull is None:
            # Its finished offsets, as the forward held them when it read them: the final ones before its
            # own slot, each written by its own sub-block alone, and the initial ones from it.
            finished = None if before is None or final is None else jnp.where(before, final, initial)
            _, pull = jax.vjp(functools.partial(replayed, index, others_i, rng_i, metadata), weights_i, row_i,
                              opened, finished, fixed, row_weights, [metadata[place] for place in moving],
                              hoisted)
        # Its output's cotangent: the next sub-block's input's, its endpoint's (every read past the span) and
        # its slot's of the finished offsets the later sub-blocks read (`(out - opened).astype(...)`).
        own = 0 if d_finished is None else jax.lax.dynamic_index_in_dim(
            d_finished, index, 0, keepdims=False).astype(sdt)
        d_sown_i = jax.tree.map(lambda zero, cotangent: cotangent if zero is None else zero, inert, d_sown_i,
                                is_leaf=lambda leaf: leaf is None)
        d_weights_i, d_row_i, d_opened, d_read, d_fixed_i, d_row_weights_i, d_moving_i, d_hoisted_i = pull(
            (d_out + d_endpoint.astype(sdt) + own, d_sown_i))
        if before is not None:
            d_finished = d_finished + jnp.where(before, d_read, jnp.zeros_like(d_read))
            d_initial = d_initial + jnp.where(before, jnp.zeros_like(d_read), d_read)
        carried = (d_opened - own, d_finished, d_initial,
                   jax.tree.map(jnp.add, d_fixed, d_fixed_i),
                   jax.tree.map(jnp.add, d_row_weights, d_row_weights_i),
                   jax.tree.map(jnp.add, d_moving, d_moving_i),
                   [held + (each if _differentiable(leaf) else 0)
                    for held, each, leaf in zip(d_hoisted, d_hoisted_i, hoisted, strict=True)])
        return carried, (d_weights_i, d_row_i)

    # Each cotangent the walk carries at zero, none where the span reads no finished offsets.
    zeros = [jax.tree.map(jnp.zeros_like, each) for each in (stream, final, initial, fixed, row_weights)]
    # What the program closes over, each its own cotangent: an integer's a placeholder (no float0 carried).
    start = (*zeros, [jnp.zeros_like(metadata[place]) for place in moving],
             [jnp.zeros_like(leaf) if _differentiable(leaf) else jnp.zeros((), jnp.float32)
              for leaf in hoisted])
    steps = (jnp.arange(count, dtype=jnp.int32), weights, others, rngs, rows, opened_all, d_endpoints, d_sown,
             pulls)
    (d_stream, _, d_initial, d_fixed, d_row_weights, d_moving, d_hoisted), (d_weights, d_rows) = jax.lax.scan(
        back, start, steps, reverse=True)
    # The metadata's cotangents, the moving leaves' summed over the sub-blocks, every other's zero.
    d_metadata = [zero_from_primal(leaf) for leaf in metadata]
    for place, summed in zip(moving, d_moving, strict=True):
        d_metadata[place] = summed
    # Each operand's cotangent, its leaves in the operands' order, those of the `live` leaves returned.
    d_hoisted = [each if _differentiable(leaf) else zero_from_primal(leaf)
                 for each, leaf in zip(d_hoisted, hoisted, strict=True)]
    # Each value the replay or the forward closes over its cotangent in its own slot, the other slot zero.
    pair = (_zeros(own), d_hoisted) if pulls is None else (d_hoisted, _zeros(held))
    formed = (d_weights, _zeros(others), _zeros(rngs), d_rows, d_stream, d_initial, d_fixed,
              d_row_weights, d_metadata, *pair)
    leaves = jax.tree.leaves(formed)
    return tuple(leaves[index] for index in live)


def _differentiable(leaf) -> bool:
    """Whether a derivative moves `leaf`: a float's, an integer's or a boolean's not."""
    return jnp.issubdtype(leaf.dtype, jnp.inexact)


def _zeros[T](operand: T) -> T:
    """An operand's zero cotangent, its leaves' (`zero_from_primal`)."""
    return jax.tree.map(zero_from_primal, operand)


__all__ = ["SPANNED_ENDPOINTS", "in_recomputed_pass", "offloads", "recomputed_pass", "spanned_run"]
