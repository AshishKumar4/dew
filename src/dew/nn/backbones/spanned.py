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

import contextlib
import contextvars
import dataclasses
import functools
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.ad_checkpoint import checkpoint_name
from jax.dtypes import float0

from dew import _cache, _facts
from dew._records import scoped
from dew.batch import sows_appended

from ..attention_residuals import (
    SpanCarry,
    SpannedBundle,
    SpanReads,
    SpanState,
    merge_period_rows,
    span_reading,
    span_reading_slots,
    split_period_rows,
)
from ..derivatives import (
    Realization,
    Statement,
    added_cotangent,
    bind,
    differentiable,
    with_cotangent_arrived,
    zero_cotangent,
    zero_like,
)
from ..pass_rules import split_slots
from ..programs import holes
from ..protocols import fixed_remat
from ..scoped import applied_in_scope
from ..sharding import scanned_run, with_stacked_axes, with_unstacked_axes
from .decoder_block import RematPolicy, Rematted, scanned_remat, span_forward
from .layer_names import run_name
from .loop_stopping import converted_with_avals

if TYPE_CHECKING:
    from .decoder_stack import Loop

SPANNED_ENDPOINTS = "spanned_endpoints"
"""The name a spanned pass's endpoints and sows take (`spanned_run`): what its reverse reads, which a
checkpoint over the pass keeps (`recomputed_pass`) in place of running its sub-blocks again before the
reverse recomputes each one."""

_RECOMPUTED = _cache.read_as_fact(_cache.outside_pricing(
    contextvars.ContextVar("dew.nn.backbones.spanned: a recomputed pass", default=False)))
"""Whether a loop's checkpoint over its pass (`recomputed_pass`) holds the span being traced: its reverse
then recomputes each sub-block from the kept endpoints, whatever its run's rung keeps (`spanned_run`). Read by
no kernel's price (`_cache.outside_pricing`), and only as a fact (`in_recomputed_pass`), as
`decoder_stages.LOOPED`: a marked span held with the facts it read that never asks (a kernel's, within a
sub-block) keys alike inside and outside a recomputed pass, and is traced once for both."""

@contextlib.contextmanager
def in_recomputed() -> Iterator[None]:
    """Within the block, a recomputed loop pass (`in_recomputed_pass`), its own answers of the fact kept from
    the recordings around it (`_facts.answering`, as `decoder_stages.walking_a_loop`): a trace held around the
    pass (a step's at the compile point) is taken again outside it, where its caller's answer is its own."""
    with _facts.answering(in_recomputed_pass), scoped(_RECOMPUTED, value=True):
        yield


def recomputed_pass[**Given, Value](function: Callable[Given, Value],
                                    model: nn.Module | None = None) -> Callable[Given, Value]:
    """A loop's pass `function` (a Flax module function) checkpointed whole whatever the rung
    (`fixed_remat`), its backward recomputing it but for its spans' endpoints and sows
    (`SPANNED_ENDPOINTS`), which it keeps, in pinned host memory where `model`'s rung keeps anything there
    (`offloads`), on the device otherwise: a pass kept nothing, and its backward ran every span's sub-blocks
    forward once more before each span's reverse recomputed them a sub-block at a time."""
    @functools.wraps(function)
    def recomputed(*args: Given.args, **kwargs: Given.kwargs) -> Value:
        with in_recomputed():
            return function(*args, **kwargs)

    kept = (jax.checkpoint_policies.save_and_offload_only_these_names(
                names_which_can_be_saved=(), names_which_can_be_offloaded=(SPANNED_ENDPOINTS,),
                offload_src="device", offload_dst="pinned_host")
            if model is not None and offloads(model)
            else jax.checkpoint_policies.save_only_these_names(SPANNED_ENDPOINTS))
    return nn.remat(fixed_remat(recomputed), policy=kept)


@runtime_checkable
class LoopRematted(Rematted, Protocol):
    """A module looping its passes under a remat policy (a decoder's): its loop says whether a training step
    recomputes them (`Loop.checkpoints`), which a rung keeping them on the host asks (`offloads`)."""

    loop: "Loop | None"


def offloads(model: nn.Module) -> bool:
    """Whether `model`'s rung keeps anything in host memory: residuals it offloads (`RematPolicy.offload`),
    or, where its loop recomputes its passes (`Loop.checkpoints`), those passes
    (`RematPolicy.spanned_offload`); a DiT's or a fallback's remat choice names neither. A pass its loop
    recomputes then keeps its spans' endpoints there (`recomputed_pass`), and a cut window keeping one history
    of its passes' endpoints each pass's inputs beside them (`loop_window._dedup_window_passes`)."""
    if not (isinstance(model, Rematted) and isinstance(model.remat, RematPolicy)):
        return False
    passes = isinstance(model, LoopRematted) and model.loop is not None and model.loop.checkpoints
    return bool(model.remat.offload) or (model.remat.spanned_offload and passes)


@_facts.traced_fact
def in_recomputed_pass() -> bool:
    """Whether a loop's checkpoint over its pass holds the run being traced (`recomputed_pass`), which keeps
    a span's endpoints alone: a run there spans its sub-blocks whatever it reads (`spanned_run`). The state's
    one reader (`_RECOMPUTED`)."""
    return _RECOMPUTED.get()


def spanned_run(run: nn.Module, carry: SpanCarry | jax.Array, bank: SpanReads | None, rows, *,
                attention_metadata, first: int, kept: tuple[str, ...] | None = None,
                chunk: int | None = None, store=None) -> SpanCarry | jax.Array:
    """`carry`'s stream through `run`'s repeats of its `period` of layers from `first`, each a sub-block,
    as the run's scan steps them (`decoder_stack._scanned_runs`), bound with the write-once reverse (the
    module's docstring): a later residual-read pass's sub-blocks each reading `bank`'s reads over the pass's
    finished offsets at its row of `rows` (`SpanReads.reading`); a first pass's (`bank.parameters` None)
    and a plain run's in a pass the loop recomputes (`bank` None, `carry` its stream alone) reading none.
    It returns the stream past the last sub-block, beside the state past it where `carry` holds one, each
    sub-block's offset written in the state's dtypes (`SpanState.closed`'s). Under a rung saying so
    (`RematPolicy.spanned_local`), the reverse recomputes each sub-block outside its layers' checkpoint, by
    the one program the forward keeping the endpoints alone runs (`decoder_block.span_forward`). What the
    layers sow is stacked on the run's iteration axis, as the run's scan stacks it, a box its module made
    naming that axis none (`with_stacked_axes`), and each sub-block reads its row of the stacked parameters
    and collections, a box's names its row's (`with_unstacked_axes`), as Flax's scan of the run cuts them
    (row 16971).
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
    arrays, given_of, metadata_of, store_of = _span_operands(attention_metadata, store)

    # What a sub-block reads that a derivative moves (a cross-attention's context, a provider's keys and
    # values).
    moving = tuple(place for place, leaf in enumerate(arrays) if differentiable(leaf))
    # Outside a recomputed pass, each sub-block saves its own pullback (`saveable_args=False` suppresses
    # verbatim primal arguments such as `fixed` and the pre-split `finished` slots, which `_pulled` restores
    # from `endpoints` before invoking the pullback; row 16804, 17070).
    pulled = not in_recomputed_pass()
    policy = jax.checkpoint_policies.save_only_these_names(*kept) if pulled and kept is not None else None
    row_groups = (tuple(run.groups) if pulled and reading is not None and isinstance(run, _ChunkedStage)
                  else ())

    def sub_block(apply, index, others_i, rng_i, metadata, weights_i, row_i, opened, finished, fixed,
                  weighing, read):
        # A sub-block of what its derivative moves: its weights, its row (pre-split per group with `valid`
        # folded in when `pulled`), the stream it opens at, the finished offsets (pre-split into verbatim
        # slots when `pulled`), the fixed sources, the rows' weights and the metadata's moving leaves
        # (`read`). The reads' row weights and what the model's own context holds for its layers
        # (`_cache.ambient`) are operands both, so a sub-block the reverse replays after that context closed
        # reads them as it did.
        row_weights, held = weighing
        if reading is None:
            reads = None
        elif pulled:
            reads = span_reading_slots(reading, fixed, finished, row_weights, opened, index, row_i,
                                       row_groups)
        else:
            reads = span_reading(reading, fixed, row_weights, opened, finished, index, row_i)
        given = list(metadata)
        for place, leaf in zip(moving, read, strict=True):
            given[place] = leaf
        # Applied over its own row in the run's own scope (`applied_in_scope`), at its layers (`scanned_run`),
        # as `decoder_stack._updated_in_backward` applies a run's layer.
        with scanned_remat(), scanned_run(path, first), _cache.ambient_as(held):
            return apply({"params": weights_i, **others_i}, rng_i, opened, train=True, decode=False,
                         kv_store=store_of(given), per_layer_input=None,
                         attention_metadata=metadata_of(given), prior_bank=reads)

    def spanning(apply, rngs):
        row = functools.partial(sub_block, apply)
        if policy is not None:
            row = jax.checkpoint(fixed_remat(row), policy=policy, prevent_cse=False)

        operands = (weights, others, rngs, rows, stream, initial, fixed, (read_weights, _cache.ambient()))
        slices = None if pulled else _chunk_slices(run, chunk)
        if slices is None:
            # The sub-block's program, staged in the forward's context, and the values it closes over that a
            # derivative moves (an interceptor's trainable coefficient), operands of the span's rule: one
            # keeping its pullbacks, or where the reverse recomputes it, the one program its forward runs and
            # its reverse replays (`span_forward`), so the replay recomputes the endpoints the forward kept
            # exactly.
            program, hoisted_raw = _staged(row, operands, arrays, moving, forward=not pulled,
                                           row_groups=row_groups)
            run_block = _row_of(program)
            hoisted = list(hoisted_raw)
            call_operands = operands
            def step_fwd(index, o_i, rng_i, md, w_i, r_i, op, fin, fx, rw, rd, hs):
                return run_block(index, o_i, rng_i, md, w_i, r_i, op, fin, fx, rw, rd, hs), None
            replayed = functools.partial(_replay_whole, run_block)
        else:
            run_block = None
            call_operands, hoisted, step_fwd, replayed = _chunked_step(
                apply, slices, path, first, reading, moving, arrays, given_of, operands)

        capture_bundle = bool(not pulled and reading is not None and reading.capture_bundle)
        replay_record = reading.replay_record if (not pulled and reading is not None) else None
        return _bind_spanned(call_operands, arrays, hoisted, step_fwd, run_block, replayed, count, moving,
                             pulled, row_groups, capture_bundle=capture_bundle, replay_record=replay_record)

    endpoints, sown, bundle = applied_in_scope(run, spanning, rows=count)
    for name, tree in with_stacked_axes(sown, 1).items():
        for key, subtree in tree.items():
            run.put_variable(name, key, subtree)
    return endpoints[-1] if state is None else _closed(stream, state, endpoints, bundle=bundle)


def _span_operands(attention_metadata, store):
    """The call's metadata and the publications the layers before a span's run left (`store`, which its
    layers only read, `decoder_stack._run_store`: a provider's keys and values) as the span's rule takes
    them: their arrays, operands of the rule (`holes`), the two rebuilt from a list of those
    (`given_of`), and each apart, a store a dict of its own, as a layer handed one writes into it."""
    arrays, given_of = holes((attention_metadata, store),
                             lambda leaf: isinstance(leaf, jax.Array | np.ndarray))

    def metadata_of(given):
        return given_of(given)[0]

    def store_of(given):
        held = given_of(given)[1]
        return None if held is None else dict(held)

    return arrays, given_of, metadata_of, store_of


def _bind_spanned(call_operands, arrays, hoisted, step_fwd, run_block, replayed, count: int,
                  moving: tuple[int, ...], pulled: bool, row_groups: tuple[tuple[int, int], ...] = (), *,
                  capture_bundle: bool = False, replay_record: tuple[jax.Array, SpannedBundle] | None = None):
    """Build the scanned forward and write-once custom reverse binding for `spanned_run`."""
    def scanned(w_in, o_in, rngs_in, r_in, stream_in, initial_in, fixed_in, rw_in, metadata, hoisted_in,
                *, is_vjp: bool):
        def step(carried, xs):
            opened, finished = carried
            index, weights_i, others_i, rng_i, row_i = xs
            read = [metadata[place] for place in moving]
            finished_arg = None if finished is None else (split_slots(finished)[:-1] if pulled else finished)
            row_arg = (split_period_rows(row_i, index, groups=row_groups, fixed_count=len(fixed_in),
                                         finished_count=count - 1)
                       if row_groups and row_i is not None else row_i)
            step_ops = (weights_i, row_arg, opened, finished_arg, fixed_in, rw_in, read, hoisted_in)
            if is_vjp:
                run_i = functools.partial(run_block, index, others_i, rng_i, metadata)
                (out, sown), saved_i = jax.vjp(run_i, *step_ops, saveable_args=False)
            else:
                (out, sown), saved_i = step_fwd(index, others_i, rng_i, metadata, *step_ops)
            if finished is not None:
                finished = jax.lax.dynamic_update_index_in_dim(
                    finished, (out - opened).astype(finished.dtype), index, 0)
            return (out, finished), (out, sown, saved_i)

        return jax.lax.scan(step, (stream_in, initial_in),
                            (jnp.arange(count, dtype=jnp.int32), w_in, o_in, rngs_in, r_in))[1]

    def value(*given):
        endpoints, sown, _ = scanned(*given, is_vjp=False)
        return endpoints, sown

    def forward(*given):
        endpoints, sown, saved_steps = scanned(*given, is_vjp=pulled)
        if pulled:
            endpoints, sown = checkpoint_name((endpoints, sown), SPANNED_ENDPOINTS)
        else:
            endpoints, sown, saved_steps = checkpoint_name(
                (endpoints, sown, saved_steps), SPANNED_ENDPOINTS)
        return (endpoints, sown), (endpoints, saved_steps)

    reverse = functools.partial(_pulled, replayed, count, moving, pulled, row_groups)
    if capture_bundle:
        w_c, o_c, rngs_c, r_c, stream_c, initial_c, fixed_c, rw_c = call_operands
        endpoints, sown, saved_steps = scanned(
            w_c, o_c, rngs_c, r_c, stream_c, initial_c, fixed_c, rw_c, arrays, hoisted, is_vjp=False)
        return endpoints, sown, SpannedBundle(sown, saved_steps)
    if replay_record is not None:
        r_endpoints, (r_sown, r_saved) = replay_record

        def replay_value(*given):
            return value(*given[:-3])

        def replay_fwd(*given):
            ep, sw, sv = given[-3:]
            return (ep, sw), (ep, sv)

        def replay_rev(saved, operands, cotangent, live):
            base_ops = operands[:-3]
            base_n = len(jax.tree.leaves(base_ops))
            base_live = tuple(i for i in live if i < base_n)
            base_grads = reverse(saved, base_ops, cotangent, base_live)
            extra_zeros = jax.tree.leaves(_zeros(operands[-3:]))
            base_it = iter(base_grads)
            return tuple(next(base_it) if i < base_n else extra_zeros[i - base_n] for i in live)

        spanned = bind(
            Statement("test_a_residual_read_pass_holds_every_order_through_its_span", meaning=replay_value),
            Realization(replay_value, forward=replay_fwd, nested=False, pulled=replay_rev))
        endpoints, sown = spanned(*call_operands, arrays, hoisted, r_endpoints, r_sown, r_saved)
        return endpoints, sown, None
    spanned = bind(
        Statement("test_a_residual_read_pass_holds_every_order_through_its_span", meaning=value),
        Realization(value, forward=forward, nested=False, pulled=reverse))
    endpoints, sown = spanned(*call_operands, arrays, hoisted)
    return endpoints, sown, None


def _staged(row: Callable, operands: tuple, metadata: list, moving: tuple[int, ...], *,
            forward: bool, row_groups: tuple[tuple[int, int], ...] = ()) -> tuple[Callable, list]:
    """The program of a span's sub-block `row`, staged where the forward calls it (`jax.closure_convert`)
    over the first of the span's stacked `operands` (its weights, collections, streams and rows; its stream,
    initial offsets, fixed sources and row weights whole), in the forward's own context: the method
    interceptors installed around the call and a quantization's hooks (a direct `qwix.quantize_model`'s,
    installed for the model's call alone), which a reverse run after that call returned no longer meets (row
    17115's review). In the `forward` of a span whose reverse recomputes it, its layers run outside their
    checkpoint where their rung says so (`span_forward`), bound into the staged callable, which the reverse
    replays. The program, and the values it closes over that a derivative moves, which the span's rule takes
    as operands, their cotangents its own. Staged from the rows' types alone (`jax.eval_shape`): an eager
    call reads no row of its banks to stage it (row 17398)."""
    weights, others, rngs, rows, stream, initial, fixed, row_weights = operands
    first = jax.eval_shape(lambda *stacked: jax.tree.map(lambda leaf: leaf[0], stacked),
                           others, rngs, weights, rows)
    finished_sample = (jax.eval_shape(lambda finished: split_slots(finished)[:-1], initial)
                       if not forward and initial is not None else initial)
    row_sample = (jax.eval_shape(
        functools.partial(split_period_rows, groups=row_groups, fixed_count=len(fixed),
                          finished_count=initial.shape[0] - 1),
        first[3], jax.ShapeDtypeStruct((), jnp.int32))
        if row_groups and initial is not None and first[3] is not None else first[3])
    return jax.closure_convert(_in_forward(row) if forward else row, jax.ShapeDtypeStruct((), jnp.int32),
                               first[0], first[1], metadata, first[2], row_sample, stream, finished_sample,
                               fixed, row_weights, [metadata[place] for place in moving])


def _in_forward(row: Callable) -> Callable:
    """`row` traced as a span's forward (`span_forward`), the phase bound into a callable of its own, which
    closure conversion keys its staged program on."""
    def forward(*given):
        with span_forward():
            return row(*given)
    return forward


def _row_of(program: Callable) -> Callable:
    """A staged sub-block program (`_staged`) as one call `(index, others, rng, metadata, weights, row,
    opened, finished, fixed, row_weights, read, hoisted)`, what it closes over its last operand."""
    def row(*given):
        *head, hoisted = given
        return program(*head, *hoisted)
    return row


def _closed(stream: jax.Array, state: SpanState, endpoints: jax.Array, *,
            bundle: SpannedBundle | None = None) -> SpanCarry:
    """The carry past a span's last sub-block, from the `stream` it opened at and its sub-blocks' `endpoints`:
    each sub-block's offset written lazily as `SpanOffsets` (reusing `SPANNED_ENDPOINTS`), the finished ones
    where `state` reads them."""
    from ..pass_rules import SpanOffsets

    last, opened = endpoints[-1], _opened(stream, endpoints)
    finished = None if state.finished is None else (endpoints - opened).astype(state.finished.dtype)
    written = SpanOffsets(stream[None].astype(endpoints.dtype), endpoints,
                          () if bundle is None else (bundle,))
    return SpanCarry(last, SpanState(last, finished, written, jnp.asarray(endpoints.shape[0], jnp.int32)))


def _opened(stream: jax.Array, endpoints: jax.Array) -> jax.Array:
    """The stream each sub-block opened at, `[blocks, ...]`: the pass's `stream`, then each endpoint but the
    last; each sub-block's finished offset its endpoint less it (`spanned_run`'s, its reverse's)."""
    return jnp.concatenate([stream[None], endpoints[:-1]], axis=0)


def _replay_whole(run_block: Callable, index, others_i, rng_i, metadata, weights_i, row_i, opened, finished,
                  fixed, row_weights, read, hoisted, saved_i, cotangent_pair):
    """Unchunked sub-block replay pullback: differentiates the whole sub-block once from `opened`."""
    del saved_i
    _, pull = jax.vjp(functools.partial(run_block, index, others_i, rng_i, metadata), weights_i, row_i,
                      opened, finished, fixed, row_weights, read, hoisted)
    return pull(cotangent_pair)


def _pulled(replayed, count: int, moving: tuple[int, ...], has_pulls: bool,
            row_groups: tuple[tuple[int, int], ...], saved, operands, cotangent, live) -> tuple:
    """`spanned_run`'s reverse over its `count` sub-blocks, each one's derivative its saved pullback, or its
    sub-block recomputed by `replayed` (whole or physically chunked), what it closes over (`hoisted`) an
    operand whose cotangent sums over the sub-blocks: every live operand's cotangent, its leaves in the
    operands' order. A span reading no finished offsets (`initial` None: a first pass's, a plain run's)
    passes no cotangent through them."""
    endpoints, saved_steps = saved
    weights, others, rngs, rows, stream, initial, fixed, row_weights, metadata, hoisted = operands
    d_endpoints, d_sown = cotangent
    sdt = stream.dtype
    # The finished offsets the last sub-block read: all but its own slot the pass's, `final`; the walk gives
    # each slot back its initial offset as it reaches the sub-block that wrote it, so each sub-block reads
    # the pass's before its slot and the initial ones from it, one buffer written a slot a step.
    final = None if initial is None else (endpoints - _opened(stream, endpoints)).astype(initial.dtype)
    # What its sub-blocks sow each its own cotangent: an integer's a zero of its row's shape, which no scan
    # carries (a placeholder in its place).
    inert = jax.tree.map(lambda leaf: None if differentiable(leaf) else np.zeros(leaf.shape[1:], float0),
                         d_sown)
    d_sown = jax.tree.map(
        lambda leaf: leaf if differentiable(leaf) else jnp.zeros((count,), jnp.float32), d_sown)

    def back(carried, xs):
        d_out, finished, d_read_all, d_fixed, d_row_weights, d_moving, d_hoisted = carried
        index, weights_i, others_i, rng_i, row_i, d_endpoint, d_sown_i, saved_i = xs
        # The stream it opened at: the pass's, or the endpoint of the sub-block before it.
        opened = jnp.where(index == 0, stream, jax.lax.dynamic_index_in_dim(
            endpoints, jnp.maximum(index - 1, 0), 0, keepdims=False))
        # Its output's cotangent: the next sub-block's input's, its endpoint's (every read past the span) and
        # its slot's of the finished offsets the later sub-blocks read (`(out - opened).astype(...)`), which
        # the one buffer of the slots' cotangents holds until here; from here on, that slot's reads are of the
        # initial offset.
        own = 0
        if finished is not None:
            own = jax.lax.dynamic_index_in_dim(d_read_all, index, 0, keepdims=False).astype(sdt)
            d_read_all = jax.lax.dynamic_update_index_in_dim(
                d_read_all, jnp.zeros_like(d_read_all[0]), index, 0)
            finished = jax.lax.dynamic_update_index_in_dim(
                finished, jax.lax.dynamic_index_in_dim(initial, index, 0, keepdims=False), index, 0)
        d_out_i = d_out + d_endpoint.astype(sdt) + own
        if has_pulls:
            d_sown_restored = jax.tree.map(lambda zero, cot: cot if zero is None else zero, inert, d_sown_i,
                                           is_leaf=lambda leaf: leaf is None)
            finished_slots = None if finished is None else split_slots(finished)[:-1]
            row_arg = (split_period_rows(row_i, index, groups=row_groups, fixed_count=len(fixed),
                                         finished_count=count - 1)
                       if row_groups and row_i is not None else row_i)
            step_ops = [weights_i, row_arg, opened, finished_slots, fixed, row_weights,
                        [metadata[place] for place in moving], hoisted]
            pulled_grads = saved_i.replace(args_res=step_ops)((d_out_i, d_sown_restored))
        else:
            d_sown_arg = (d_sown_i if saved_i is not None else jax.tree.map(
                lambda zero, cot: cot if zero is None else zero, inert, d_sown_i,
                is_leaf=lambda leaf: leaf is None))
            pulled_grads = replayed(
                index, others_i, rng_i, metadata, weights_i, row_i, opened, finished, fixed, row_weights,
                [metadata[place] for place in moving], hoisted, saved_i, (d_out_i, d_sown_arg))
        d_weights_i, d_row_i, d_opened, d_read, d_fixed_i, d_row_weights_i, d_moving_i, d_hoisted_i = (
            pulled_grads)
        if has_pulls and row_groups and row_i is not None:
            d_row_i = merge_period_rows(d_row_i, row_i, groups=row_groups)
        if finished is not None:
            if has_pulls:
                parts = [*(s[None].astype(initial.dtype) for s in d_read), jnp.zeros_like(initial[:1])]
                d_read = jnp.concatenate(parts, axis=0)
            d_read_all = d_read_all + d_read
        # Each operand's cotangent summed on the mesh it is typed on (`added_cotangent`), a hoisted integer's
        # placeholder held.
        carried = (d_opened - own, finished, d_read_all,
                   *(jax.tree.map(added_cotangent, held, arrived) for held, arrived in (
                       (d_fixed, d_fixed_i), (d_row_weights, d_row_weights_i), (d_moving, d_moving_i))),
                   jax.tree.map(lambda held, each, leaf: added_cotangent(held, each) if differentiable(leaf)
                                else held, d_hoisted, d_hoisted_i, hoisted))
        return carried, (d_weights_i, d_row_i)

    # Each cotangent the walk carries at zero, typed as its cotangent (`zero_cotangent`: a reduced hoisted
    # coefficient's unreduced, a Manual varying one's varying), none where the span reads no finished offsets;
    # the slots' cotangents, the initial offsets' once the walk is done.
    d_stream, d_initial, d_fixed, d_row_weights = (jax.tree.map(zero_cotangent, each)
                                                   for each in (stream, initial, fixed, row_weights))
    # What the program closes over, each its own cotangent: an integer's a placeholder (no float0 carried).
    start = (d_stream, final, d_initial, d_fixed, d_row_weights,
             [zero_cotangent(metadata[place]) for place in moving],
             jax.tree.map(lambda leaf: zero_cotangent(leaf) if differentiable(leaf)
                          else jnp.zeros((), jnp.float32), hoisted))
    steps = (jnp.arange(count, dtype=jnp.int32), weights, others, rngs, rows, d_endpoints, d_sown,
             saved_steps)
    (d_stream, _, d_initial, d_fixed, d_row_weights, d_moving, d_hoisted), (d_weights, d_rows) = jax.lax.scan(
        back, start, steps, reverse=True)
    # The metadata's cotangents, the moving leaves' summed over the sub-blocks, every other's zero.
    d_metadata = [zero_cotangent(leaf) for leaf in metadata]
    for place, summed in zip(moving, d_moving, strict=True):
        d_metadata[place] = summed
    # Each operand's cotangent, its leaves in the operands' order, those of the `live` leaves returned.
    d_hoisted = jax.tree.map(lambda each, leaf: each if differentiable(leaf) else zero_cotangent(leaf),
                             d_hoisted, hoisted)
    formed = (d_weights, _zeros(others), _zeros(rngs), d_rows, d_stream, d_initial, d_fixed,
              d_row_weights, d_metadata, d_hoisted)
    leaves = jax.tree.leaves(formed)
    return tuple(leaves[index] for index in live)


def _zeros[T](operand: T) -> T:
    """An operand's zero cotangent, its leaves' (`zero_cotangent`)."""
    return jax.tree.map(zero_cotangent, operand)


@runtime_checkable
class _ChunkedStage(Protocol):
    specs: tuple
    groups: tuple[tuple[int, int], ...]


class _Chunk(NamedTuple):
    """A replay chunk of a periodic sub-block (`_chunk_slices`): its layers `[start, stop)`, the stage's
    groups it runs (`PipelineStage(running=)`) and their modules' names, which key its variables."""
    start: int
    stop: int
    groups: tuple[tuple[int, int], ...]
    names: tuple[str, ...]


def _chunk_slices(run: nn.Module, chunk: int | None) -> tuple[_Chunk, ...] | None:
    """The replay chunks of a periodic run's sub-block (a `PipelineStage`) under `chunk` layers a chunk
    (`RematPolicy.spanned_chunk`): its groups in order, each chunk as many whole groups as hold at most
    `chunk` layers, a scanned run longer than that a chunk alone, since its layers' variables are one stack
    (`layer_names.run_name`); None where one chunk holds them all, or the run repeats one layer, each
    sub-block a layer."""
    if chunk is None or not isinstance(run, _ChunkedStage):
        return None
    parts: list[list[tuple[int, int]]] = [[]]
    for first, count in run.groups:
        if parts[-1] and sum(each for _, each in parts[-1]) + count > chunk:
            parts.append([])
        parts[-1].append((first, count))
    if len(parts) < 2:
        return None
    return tuple(_Chunk(part[0][0], part[-1][0] + part[-1][1], tuple(part),
                        tuple(run_name(first, count) for first, count in part)) for part in parts)


def _slice_vars(tree: dict, keys: tuple[str, ...]) -> dict:
    return {key: tree[key] for key in keys if key in tree}


def _slice_collections(collections: dict, keys: tuple[str, ...]) -> dict:
    out = {coll: _slice_vars(tree, keys) for coll, tree in collections.items()}
    return {coll: tree for coll, tree in out.items() if tree}


def _merge_sown(parts: tuple[dict, ...]) -> dict:
    """Merge per-chunk sown collections via `batch.sows_appended` (append semantics on tuples, disjoint
    layer subtrees preserved, last write wins on overwritten scalars)."""
    merged: dict[str, dict] = {}
    for part in parts:
        for coll, tree in part.items():
            merged[coll] = sows_appended(merged[coll], tree) if coll in merged else tree
    return merged


def _chunked_step(apply, slices: tuple[_Chunk, ...], path: tuple[str, ...], first: int,
                  reading: SpanReads | None, moving: tuple[int, ...], arrays: list,
                  given_of, operands: tuple) -> tuple[tuple, list, Callable, Callable]:
    """Chunked sub-block forward and serialized pullback helpers for the shared `spanned_run` scan/reverse:
    `given_of` rebuilds the call's metadata and the publications its layers read (`spanned_run`'s)."""
    weights, others, rngs, rows, stream, initial, fixed, weighing = operands
    w_chunks = tuple(_slice_vars(weights, part.names) for part in slices)
    o_chunks = tuple(_slice_collections(others, part.names) for part in slices)
    r_chunks = ((None,) * len(slices) if rows is None
                else tuple(jax.tree.map(lambda leaf, s=part.start, e=part.stop: leaf[:, s:e], rows)
                           for part in slices))
    opened_arg_sample = None if reading is None else stream

    def make_chunk(start: int, running: tuple[tuple[int, int], ...]):
        def chunk_fn(index, others_c, rng_i, metadata, weights_c, row_c, x_in, opened, finished, fixed_in,
                     weighing_in, read):
            row_weights, held = weighing_in
            reads = (None if reading is None else dataclasses.replace(
                span_reading(reading, fixed_in, row_weights, opened, finished, index, row_c), first=start))
            given = list(metadata)
            for place, leaf in zip(moving, read, strict=True):
                given[place] = leaf
            metadata_c, store = given_of(given)
            with scanned_remat(), scanned_run(path, first), _cache.ambient_as(held):
                return apply({"params": weights_c, **others_c}, rng_i, x_in, train=True, decode=False,
                             kv_store=None if store is None else dict(store), per_layer_input=None,
                             attention_metadata=metadata_c, prior_bank=reads, running=running)

        return _in_forward(chunk_fn)

    programs, hoisted_chunks, sown_templates = [], [], []
    for part, w_c, o_c, r_c in zip(slices, w_chunks, o_chunks, r_chunks, strict=True):
        sample = jax.eval_shape(lambda *stacked: jax.tree.map(lambda leaf: leaf[0], stacked),
                                o_c, rngs, w_c, r_c)
        prog, hoist, (_, sown_shape) = converted_with_avals(
            make_chunk(part.start, part.groups), jax.ShapeDtypeStruct((), jnp.int32), sample[0], sample[1],
            arrays, sample[2], sample[3], stream, opened_arg_sample, initial, fixed, weighing,
            [arrays[place] for place in moving])
        programs.append(_row_of(prog))
        hoisted_chunks.append(list(hoist))
        sown_templates.append(sown_shape)
    replayed = tuple(programs)
    has_reads = reading is not None
    sown_inert = tuple(
        jax.tree.map(lambda leaf: None if differentiable(leaf) else np.zeros(leaf.shape, float0), tmpl)
        for tmpl in sown_templates)

    def step_fwd(index, o_i, rng_i, metadata, w_i, r_i, opened, finished, fixed_in, rw_in, read, hoisted_in):
        x = opened
        opened_in = opened if has_reads else None
        mids_i, sown_parts = [], []
        for pos, prog in enumerate(replayed):
            x, sown_c = prog(index, o_i[pos], rng_i, metadata, w_i[pos], r_i[pos], x, opened_in, finished,
                             fixed_in, rw_in, read, hoisted_in[pos])
            if pos < len(replayed) - 1:
                mids_i.append(x)
            sown_parts.append(sown_c)
        return (x, _merge_sown(tuple(sown_parts))), jnp.stack(mids_i, axis=0)

    def step_pull(index, o_i, rng_i, metadata, w_i, r_i, opened, finished, fixed_in, rw_in, read, hoisted_in,
                  mids_i, cotangent_pair):
        d_x, d_sown_i = cotangent_pair
        sown_primals = tuple(
            jax.tree.map(lambda leaf: zero_like(leaf) if differentiable(leaf)
                         else jnp.zeros((), jnp.float32), tmpl)
            for tmpl in sown_templates)
        _, pull_sown = jax.vjp(_merge_sown, sown_primals)
        (d_sown_parts,) = pull_sown(d_sown_i)
        num_chunks = len(replayed)
        d_w_parts: list = [None] * num_chunks
        d_r_parts: list = [None] * num_chunks
        d_h_parts: list = [None] * num_chunks
        d_op_acc = d_rd_acc = d_fx_acc = d_rw_acc = d_mv_acc = None
        opened_in = opened if has_reads else None
        for pos in range(num_chunks - 1, -1, -1):
            x_in = opened if pos == 0 else mids_i[pos - 1]
            replay_in = (w_i[pos], r_i[pos], x_in, opened_in, finished, fixed_in, rw_in, read,
                         hoisted_in[pos])
            # Order prior chunk's source-bar accumulations (`d_op_acc`, `d_rd_acc`, `d_fx_acc`) ahead of the
            # next chunk's replay so source gradients do not pile up simultaneously across chunks.
            (d_x, d_op_acc, d_rd_acc, d_fx_acc), replay_in = with_cotangent_arrived(
                (d_x, d_op_acc, d_rd_acc, d_fx_acc), replay_in)
            _, pull = jax.vjp(functools.partial(replayed[pos], index, o_i[pos], rng_i, metadata), *replay_in)
            d_sown_c = jax.tree.map(
                lambda zero, cot: cot if zero is None else zero, sown_inert[pos], d_sown_parts[pos],
                is_leaf=lambda leaf: leaf is None)
            d_wc, d_rc, d_x_in, d_op_c, d_rd_c, d_fx_c, d_rw_c, d_mv_c, d_hs_c = pull((d_x, d_sown_c))
            d_w_parts[pos], d_r_parts[pos], d_h_parts[pos] = d_wc, d_rc, d_hs_c
            d_x = d_x_in
            if d_op_c is not None:
                d_op_acc = d_op_c if d_op_acc is None else d_op_acc + d_op_c
            if d_rd_c is not None:
                d_rd_acc = d_rd_c if d_rd_acc is None else d_rd_acc + d_rd_c
            d_fx_acc = d_fx_c if d_fx_acc is None else jax.tree.map(added_cotangent, d_fx_acc, d_fx_c)
            d_rw_acc = d_rw_c if d_rw_acc is None else jax.tree.map(added_cotangent, d_rw_acc, d_rw_c)
            d_mv_acc = d_mv_c if d_mv_acc is None else jax.tree.map(added_cotangent, d_mv_acc, d_mv_c)
        d_opened_total = d_x if d_op_acc is None else d_x + d_op_acc
        return (tuple(d_w_parts), tuple(d_r_parts), d_opened_total, d_rd_acc, d_fx_acc, d_rw_acc, d_mv_acc,
                d_h_parts)

    call_operands = (w_chunks, o_chunks, rngs, r_chunks, stream, initial, fixed, weighing)
    return call_operands, hoisted_chunks, step_fwd, step_pull


__all__ = [
    "SPANNED_ENDPOINTS",
    "in_recomputed",
    "in_recomputed_pass",
    "offloads",
    "recomputed_pass",
    "spanned_run",
]
