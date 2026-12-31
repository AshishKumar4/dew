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
from collections.abc import Callable, Iterator, Sequence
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
    LayerRows,
    SpanCarry,
    SpannedBundle,
    SpanReads,
    SpanState,
    batched_fixed_scores,
    merge_period_rows,
    span_reading,
    span_reading_slots,
    split_period_rows,
)
from ..dense import owned, watched_or_owned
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
from ..dropout import adapter_dropout
from ..pass_rules import (
    WRITE_CONTROL_KEY,
    ResidualReads,
    WriteCarry,
    WriteSpec,
    answers_refined,
    flatten_periodic_writes,
    loop_keys,
    residual_reads,
    split_slots,
    stacked_zeros,
)
from ..precision import at_least_fp32
from ..programs import holes
from ..protocols import REFINEMENT, BankedStacks, fixed_remat
from ..scoped import applied_in_scope
from ..sharding import over_replicas, scanned_run, with_stacked_axes, with_unstacked_axes
from .decoder_block import RematPolicy, Rematted, scan_unroll, scanned_remat, span_forward
from .layer_names import run_name
from .loop_stopping import converted_with_avals, eval_avals

if TYPE_CHECKING:
    from .decoder_stack import Loop, RunPasses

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
                attention_metadata, first: int, passes: "RunPasses", kept: tuple[str, ...] | None = None,
                chunk: int | None = None, store=None, write_spec: WriteSpec | None = None,
                body_specs: Sequence = ()) -> tuple[SpanCarry | WriteCarry | jax.Array, dict]:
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
    (row 16971). What a loop's passes publish (`passes`, `pass_published.PassPublished`) each sub-block
    reads its own rows of, operands as its rows are, and publishes its own, its outputs as its sows are,
    each position's `[repeats, ...]` returned beside the stream (`decoder_stack.RunPasses.update`).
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
    # The span's write control: its sub-blocks' own (`SpanReads.writes`), else the run's.
    ws = bank.writes if isinstance(bank, SpanReads) and bank.writes is not None else write_spec
    is_periodic = isinstance(run, _ChunkedStage)
    arrays, given_of, metadata_of, store_of = _span_operands(
        attention_metadata, None if store is None else passes.stripped(store))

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
    # Each sub-block's rows beside its write control's (its controlled layers' priors and tables) and its rows
    # of the passes' publications, and the reads' row weights beside the control's, operands of the span's
    # rule all.
    rows = (rows, None if ws is None else (ws.prior, ws.tables), passes.rows(store))
    weighing = (read_weights, _cache.ambient(), None if ws is None else ws.weights)

    def sub_block(apply, index, others_i, rng_i, metadata, weights_i, row_i, opened, finished, fixed,
                  weighing, read):
        # A sub-block of what its derivative moves: its weights, its row (pre-split per group with `valid`
        # folded in when `pulled`), the stream it opens at, the finished offsets (pre-split into verbatim
        # slots when `pulled`), the fixed sources, the rows' weights and the metadata's moving leaves
        # (`read`). The reads' row weights and what the model's own context holds for its layers
        # (`_cache.ambient`) are operands both, so a sub-block the reverse replays after that context closed
        # reads them as it did.
        r_i, writes_i, passed_i = row_i
        row_weights, held, write_weights = weighing
        reads = _sub_block_reads(reading, pulled, row_groups, fixed, finished, row_weights, opened, index,
                                 r_i)
        given = list(metadata)
        for place, leaf in zip(moving, read, strict=True):
            given[place] = leaf
        reads, kv_in = _written(ws, writes_i, write_weights, reads, store_of(given), periodic=is_periodic)
        kv_in = _passed_in(kv_in, passes.given(passed_i, periodic=is_periodic))
        # Applied over its own row in the run's own scope (`applied_in_scope`), at its layers (`scanned_run`),
        # as `decoder_stack._updated_in_backward` applies a run's layer.
        with scanned_remat(), scanned_run(path, first), _cache.ambient_as(held):
            (out, writes, published), sown_i = apply(
                {"params": weights_i, **others_i}, rng_i, opened, train=True, decode=False, kv_store=kv_in,
                per_layer_input=None, attention_metadata=metadata_of(given), prior_bank=reads)
        return out, (sown_i, writes, passes.iterated(published, periodic=is_periodic))

    def spanning(apply, rngs):
        row = functools.partial(sub_block, apply)
        if policy is not None:
            row = jax.checkpoint(fixed_remat(row), policy=policy, prevent_cse=False)
        operands = (weights, others, rngs, rows, stream, initial, fixed, weighing)
        slices = None if pulled else _chunk_slices(run, chunk)
        if slices is None:
            run_block, hoisted, step_fwd, replayed = _whole_step(row, operands, arrays, moving, pulled,
                                                                 row_groups)
            call_operands = operands
        else:
            run_block = None
            call_operands, hoisted, step_fwd, replayed = _chunked_step(
                apply, slices, path, first, reading, moving, arrays, given_of, operands, ws=ws, passes=passes)
        return _bind_spanned(
            call_operands, arrays, hoisted, step_fwd, run_block, replayed, count, moving, pulled, row_groups,
            capture_bundle=bool(not pulled and reading is not None and reading.capture_bundle),
            replay_record=reading.replay_record if (not pulled and reading is not None) else None,
            specs=body_specs or (run.specs if isinstance(run, _ChunkedStage) else ()))

    called = functools.partial(_call_with_store, writes=ws is not None and not is_periodic,
                               publishes=tuple(name for name in passes.names if name not in passes.read))
    endpoints, (sown, stacked_writes, published), bundle = applied_in_scope(
        run, spanning, rows=count, method=called)
    flat_writes = None if stacked_writes is None else flatten_periodic_writes(stacked_writes, count)
    _sow_stacked(run, sown)
    if state is None:
        ended = endpoints[-1]
        return (ended if flat_writes is None else WriteCarry(ended, flat_writes)), published
    return _closed(stream, state, endpoints, bundle=bundle, writes=flat_writes), published


def _sub_block_reads(reading: SpanReads | None, pulled: bool, row_groups: tuple, fixed, finished, row_weights,
                     opened, index, row):
    """What a sub-block of a later evaluation reads (`spanned_run`): its finished offsets pre-split into
    verbatim slots where it keeps its own pullback (`pulled`), else whole; a first pass's and a plain run's
    none."""
    if reading is None:
        return None
    if pulled:
        return span_reading_slots(reading, fixed, finished, row_weights, opened, index, row, row_groups)
    return span_reading(reading, fixed, row_weights, opened, finished, index, row)


def _written(spec: WriteSpec | None, at: tuple, weights, reads, kv_in, *, periodic: bool):
    """A sub-block's reads and store with its write control (`spanned_run`): a period's beside its reads,
    which its stage reads, a layer's in its store; both as they are without one."""
    if spec is None:
        return reads, kv_in
    writes = dataclasses.replace(spec.at(*at), weights=weights)
    if periodic:
        return (writes if reads is None else dataclasses.replace(reads, writes=writes)), kv_in
    return reads, {**(kv_in or {}), WRITE_CONTROL_KEY: writes.slot(0)}


def _whole_step(row: Callable, operands: tuple, arrays, moving: tuple[int, ...], pulled: bool,
                row_groups: tuple):
    """A sub-block's program staged whole in the forward's context (`spanned_run`), and the values it closes
    over that a derivative moves (an interceptor's trainable coefficient), operands of the span's rule: one
    keeping its pullbacks, or where the reverse recomputes it, the one program its forward runs and its
    reverse replays (`span_forward`), so the replay recomputes the endpoints the forward kept exactly.
    Returns its row, the hoisted values, its forward step and its replay."""
    program, hoisted = _staged(row, operands, arrays, moving, forward=not pulled, row_groups=row_groups)
    run_block = _row_of(program)

    def step_fwd(index, o_i, rng_i, md, w_i, r_i, op, fin, fx, rw, rd, hs):
        return run_block(index, o_i, rng_i, md, w_i, r_i, op, fin, fx, rw, rd, hs), None
    return run_block, list(hoisted), step_fwd, functools.partial(_replay_whole, run_block)


def _sow_stacked(run: nn.Module, sown: dict) -> None:
    """What a run's sub-blocks sow, stacked on its iteration axis as the run's scan stacks it
    (`spanned_run`)."""
    for name, tree in with_stacked_axes(sown, 1).items():
        for key, subtree in tree.items():
            run.put_variable(name, key, subtree)


def _call_with_store(module, x, *, writes: bool, publishes: tuple[str, ...], kv_store, **call):
    """Run a sub-block (a `DecoderBlock`, a period's stage) inside `applied_in_scope` and return its stream,
    its write control's writes (a layer's captured attention write where `writes`, a stage's its own) and
    what it published of `publishes` (the passes' publications, `pass_published.PassPublished`), functionally,
    as `lift_direct_transform` unflattens `kv_store` into a fresh dict."""
    out = module(x, kv_store=kv_store, **call)
    stream, written = (out.stream, out.writes) if isinstance(out, WriteCarry) else (out, None)
    if writes:
        written = kv_store.pop(WRITE_CONTROL_KEY).written
    return stream, written, {name: kv_store[name] for name in publishes if name in kv_store}


def _passed_in(kv_in, given: dict):
    """A sub-block's store with its own rows of the passes' publications (`given`) beside what it reads."""
    return kv_in if not given else {**(kv_in or {}), **given}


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


def _split_row(row_i, index, *, row_groups, fixed_count: int, finished_count: int):
    """A sub-block's rows and write control (`spanned_run`), its rows split by its period's groups
    (`split_period_rows`) where it has groups and rows."""
    if not row_groups or row_i[0] is None:
        return row_i
    rows, *beside = row_i
    return split_period_rows(rows, index, groups=row_groups, fixed_count=fixed_count,
                             finished_count=finished_count), *beside


def _merged_row(d_row_i, row_i, *, row_groups):
    """The cotangent of a sub-block's rows and write control, its rows' merged from its groups' (the
    transpose of `_split_row`)."""
    if not row_groups or row_i[0] is None:
        return d_row_i
    d_rows, *beside = d_row_i
    return merge_period_rows(d_rows, row_i[0], groups=row_groups), *beside


def _bind_spanned(call_operands, arrays, hoisted, step_fwd, run_block, replayed, count: int,
                  moving: tuple[int, ...], pulled: bool, row_groups: tuple[tuple[int, int], ...] = (), *,
                  capture_bundle: bool = False, replay_record: tuple[jax.Array, SpannedBundle] | None = None,
                  specs: Sequence = ()):
    """Build the scanned forward and write-once custom reverse binding for `spanned_run`."""
    unroll = scan_unroll(specs, count, allow_in_span=True) if specs else 1
    def scanned(w_in, o_in, rngs_in, r_in, stream_in, initial_in, fixed_in, rw_in, metadata, hoisted_in,
                *, is_vjp: bool):
        def step(carried, xs):
            opened, finished = carried
            index, weights_i, others_i, rng_i, row_i = xs
            read = [metadata[place] for place in moving]
            finished_arg = None if finished is None else (split_slots(finished)[:-1] if pulled else finished)
            row_arg = _split_row(row_i, index, row_groups=row_groups, fixed_count=len(fixed_in),
                                 finished_count=count - 1)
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
                            (jnp.arange(count, dtype=jnp.int32), w_in, o_in, rngs_in, r_in),
                            unroll=unroll)[1]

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

    reverse = functools.partial(_pulled, replayed, count, moving, pulled, row_groups, unroll)
    if capture_bundle:
        w_c, o_c, rngs_c, r_c, stream_c, initial_c, fixed_c, rw_c = call_operands
        endpoints, sown, saved_steps = scanned(
            w_c, o_c, rngs_c, r_c, stream_c, initial_c, fixed_c, rw_c, arrays, hoisted, is_vjp=False)
        # The sub-blocks' writes of their write control (`sown`'s second) the next pass reads
        # (`MemoryBank.writes`), never this pass's replay: the bundle holds the sown collections alone, no
        # second copy of a pass's writes a window step apart.
        return endpoints, sown, SpannedBundle(sown[0], saved_steps)
    if replay_record is not None:
        r_endpoints, (r_sown, r_saved) = replay_record

        def replay_value(*given):
            return value(*given[:-3])

        write_avals = eval_avals(value, *call_operands, arrays, hoisted)[1][1:]

        def replay_fwd(*given):
            ep, sw, sv = given[-3:]
            return (ep, (sw, *jax.tree.map(zero_like, write_avals))), (ep, sv)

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
        functools.partial(_split_row, row_groups=row_groups, fixed_count=len(fixed),
                          finished_count=initial.shape[0] - 1),
        first[3], jax.ShapeDtypeStruct((), jnp.int32))
        if row_groups and initial is not None else first[3])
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
            bundle: SpannedBundle | None = None,
            writes: tuple[jax.Array, ...] | None = None) -> SpanCarry:
    """The carry past a span's last sub-block, from the `stream` it opened at and its sub-blocks' `endpoints`:
    each sub-block's offset written lazily as `SpanOffsets` (reusing `SPANNED_ENDPOINTS`), the finished ones
    where `state` reads them."""
    from ..pass_rules import SpanOffsets

    last, opened = endpoints[-1], _opened(stream, endpoints)
    finished = None if state.finished is None else (endpoints - opened).astype(state.finished.dtype)
    written = SpanOffsets(stream[None].astype(endpoints.dtype), endpoints,
                          () if bundle is None else (bundle,))
    count = jnp.asarray(endpoints.shape[0], jnp.int32)
    return SpanCarry(last, SpanState(last, finished, written, count, writes))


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
            row_groups: tuple[tuple[int, int], ...], unroll: int, saved, operands, cotangent,
            live) -> tuple:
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
            row_arg = _split_row(row_i, index, row_groups=row_groups, fixed_count=len(fixed),
                                 finished_count=count - 1)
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
        if has_pulls:
            d_row_i = _merged_row(d_row_i, row_i, row_groups=row_groups)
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
        back, start, steps, reverse=True, unroll=unroll)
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


def _chunk_program(apply, path: tuple[str, ...], first: int, reading: SpanReads | None,
                   moving: tuple[int, ...], given_of, start: int, running: tuple[tuple[int, int], ...],
                   window: WriteSpec | None, passes: "RunPasses"):
    """A chunk of a period's sub-block, its layers from `start` (`_chunked_step`), as its forward stages it
    (`_in_forward`): reading the span's reads from `start`, its window of the write control and its layers'
    rows of the passes' publications."""
    def chunk_fn(index, others_c, rng_i, metadata, weights_c, row_c, x_in, opened, finished, fixed_in,
                 weighing_in, read):
        rows_c, writes_c, passed_c = row_c
        row_weights, held, write_weights = weighing_in
        reads = (None if reading is None else dataclasses.replace(
            span_reading(reading, fixed_in, row_weights, opened, finished, index, rows_c), first=start))
        reads, _ = _written(window, writes_c, write_weights, reads, None, periodic=True)
        given = list(metadata)
        for place, leaf in zip(moving, read, strict=True):
            given[place] = leaf
        metadata_c, store = given_of(given)
        kv_in = _passed_in(None if store is None else dict(store), passes.given(passed_c, periodic=True))
        with scanned_remat(), scanned_run(path, first), _cache.ambient_as(held):
            (out, writes, published), sown_c = apply(
                {"params": weights_c, **others_c}, rng_i, x_in, train=True, decode=False, kv_store=kv_in,
                per_layer_input=None, attention_metadata=metadata_c, prior_bank=reads, running=running)
        return out, (sown_c, writes, passes.iterated(published, periodic=True))

    return _in_forward(chunk_fn)


def _chunked_step(apply, slices: tuple[_Chunk, ...], path: tuple[str, ...], first: int,
                  reading: SpanReads | None, moving: tuple[int, ...], arrays: list,
                  given_of, operands: tuple, *, passes: "RunPasses", ws: WriteSpec | None = None
                  ) -> tuple[tuple, list, Callable, Callable]:
    """Chunked sub-block forward and serialized pullback helpers for the shared `spanned_run` scan/reverse:
    `given_of` rebuilds the call's metadata and the publications its layers read (`spanned_run`'s)."""
    weights, others, rngs, (rows, writes, passed), stream, initial, fixed, weighing = operands
    w_chunks = tuple(_slice_vars(weights, part.names) for part in slices)
    o_chunks = tuple(_slice_collections(others, part.names) for part in slices)
    # Each chunk's rows, its layers' of the period's, and its write control, its layers' window of the
    # period's (`WriteSpec.window`).
    windows = tuple(None if ws is None else ws.at(*writes).window(part.start, part.stop - part.start)
                    for part in slices)
    def chunk_rows(part: _Chunk):
        return None if rows is None else jax.tree.map(lambda leaf: leaf[:, part.start:part.stop], rows)

    def chunk_passed(part: _Chunk):
        # Its layers' rows of the passes' publications, each position's of the period's its own.
        return {name: {position: held for position, held in positions.items()
                       if part.start <= position < part.stop} for name, positions in passed.items()}

    r_chunks = tuple((chunk_rows(part), None if window is None else (window.prior, window.tables),
                      chunk_passed(part)) for part, window in zip(slices, windows, strict=True))
    opened_arg_sample = None if reading is None else stream
    make_chunk = functools.partial(_chunk_program, apply, path, first, reading, moving, given_of,
                                   passes=passes)
    programs, hoisted_chunks, sown_templates = [], [], []
    for part, w_c, o_c, r_c, window in zip(slices, w_chunks, o_chunks, r_chunks, windows, strict=True):
        sample = jax.eval_shape(lambda *stacked: jax.tree.map(lambda leaf: leaf[0], stacked),
                                o_c, rngs, w_c, r_c)
        prog, hoist, (_, sown_shape) = converted_with_avals(
            make_chunk(part.start, part.groups, window), jax.ShapeDtypeStruct((), jnp.int32), sample[0],
            sample[1], arrays, sample[2], sample[3], stream, opened_arg_sample, initial, fixed, weighing,
            [arrays[place] for place in moving])
        programs.append(_row_of(prog))
        hoisted_chunks.append(list(hoist))
        sown_templates.append(sown_shape)
    replayed = tuple(programs)
    has_reads = reading is not None
    sown_inert = tuple(
        jax.tree.map(lambda leaf: None if differentiable(leaf) else np.zeros(leaf.shape, float0), tmpl)
        for tmpl in sown_templates)

    def merge_chunk_sown(parts):
        # The chunks' sown collections merged, their writes in layer order where the span is controlled, and
        # their layers' publications for the passes after, each position's its own chunk's.
        writes = None if ws is None else tuple(write for _, each, _ in parts for write in each or ())
        published = {name: {position: held for _, _, chunk in parts
                            for position, held in chunk.get(name, {}).items()}
                     for name in {name for _, _, chunk in parts for name in chunk}}
        return _merge_sown(tuple(sown for sown, _, _ in parts)), writes, published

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
        return (x, merge_chunk_sown(tuple(sown_parts))), jnp.stack(mids_i, axis=0)

    def step_pull(index, o_i, rng_i, metadata, w_i, r_i, opened, finished, fixed_in, rw_in, read, hoisted_in,
                  mids_i, cotangent_pair):
        d_x, d_sown_i = cotangent_pair
        sown_primals = tuple(
            jax.tree.map(lambda leaf: zero_like(leaf) if differentiable(leaf)
                         else jnp.zeros((), jnp.float32), tmpl)
            for tmpl in sown_templates)
        _, pull_sown = jax.vjp(merge_chunk_sown, sown_primals)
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
    "first_pass_runs",
    "forms_offsets",
    "in_recomputed",
    "in_recomputed_pass",
    "offloads",
    "recomputed_pass",
    "spanned_run",
]


def forms_offsets(module) -> bool:
    """Whether a residual-read loop's first pass records its sub-blocks' offsets: where a later evaluation
    reads them, or a caller collects the walk's ends (`REFINEMENT`); a call of one pass forms none."""
    collecting = (answers_refined(module.loop) and module.is_mutable_collection(REFINEMENT)
                  and not module.is_initializing())
    reads = residual_reads(module.loop)
    return module.loop.steps > 1 or collecting or (reads is not None and reads.core_read)


def first_pass_runs(module, reads: ResidualReads, span: tuple[int, int], *, train: bool,
                    decode: bool) -> tuple[tuple[tuple[int, int], ...], bool] | None:
    """How a residual-read loop's first pass groups `span`: None when it forms no offsets (`forms_offsets`,
    plain `module.stack`), else `(runs, scan_sub_block)` from `sub_block_runs` and
    `grouped and reads.block_size > 1`."""
    if not forms_offsets(module):
        return None
    grouped = grouped_pass(module, train, decode)
    return sub_block_runs(module, reads, span, grouped=grouped), grouped and reads.block_size > 1


def grouped_pass(module, train: bool, decode: bool) -> bool:
    """Only a resident training pass can group sub-blocks across layer boundaries."""
    return (train and not decode and isinstance(module, BankedStacks) and groups_sub_blocks(module)
            and scans_reads(module))


def groups_sub_blocks(module) -> bool:
    """Whether a training pass over `module` may group its alike sub-blocks (`sub_block_runs`), and so
    whether a stage-local store holds them stacked as one run (`decoder_stages._read_runs`): resident layers
    no stochastic layer, adapter dropout or rule's owner (`owned`) runs. Read alike where the store is
    laid out and in every pass that reads it: the model's own config, and what its own `apply` enters, which
    a store's layout is read through (`dew.nn.scoped.read_over`). A watch's interceptor or a caller's
    capture holds in the pass alone (`scans_reads`): it leaves a store laid out grouped, which its pass reads
    apart (`_held_apart`), and no store described otherwise than it is laid out."""
    from .decoder_stack import weights_on_host
    from .decoder_stages import scanned

    return (scanned(module) and not module.drops_masks and not adapter_dropout() and not owned()
            and not weights_on_host(module.variables))


def sub_block_runs(module, reads: ResidualReads, span: tuple[int, int], *, grouped: bool,
                   keys: Sequence | None = None) -> tuple[tuple[int, int], ...]:
    """The runs `[start, end)` a pass over `span` takes its sub-blocks in: each by itself, or in a training
    pass (`grouped`) with those after it whose layers repeat its own, as the stack's scan keys read them
    (`keys` where given: a store's, `decoder_stages.resident_view`), as many as one run holds
    (`CausalTransformer.bank_layers`), two or more of them one scan of their period (`SpanReads`), so one body
    runs each, and one run a stage-local store holds stacked (`decoder_stages.resident_view`). Each sub-block
    traced apart, a pass traced, lowered and compiled every layer of its block, and a step every pass again
    (row 16551). One whose leaves stack with the run's on no one Explicit mesh
    (`decoder_stages.span_stackable`) opens a run of its own (row 19275), decided here, before a scan's bank
    is made, so no stack refuses a run its bank was made for."""
    from .decoder_stages import span_stackable

    blocks = reads.sub_blocks(span)
    if not grouped:
        return blocks
    keys = module.scan_keys if keys is None else keys
    size, runs = reads.block_size, []
    for start, end in blocks:
        first = runs[-1][0] if runs else start
        if (first < start and (module.bank_layers is None or end - first <= module.bank_layers)
                and keys[start:end] == keys[first:first + size]
                and span_stackable(module, (first, end), size)):
            runs[-1] = (first, end)
        else:
            runs.append((start, end))
    return tuple(runs)


def recorded_reads(x, reads: ResidualReads, span: tuple[int, int], *,
              writes: WriteSpec | None = None) -> SpanReads:
    """A first pass's sub-blocks as one scan of their period (`sub_block_runs`), each recording its offset in
    at least float32, reading nothing."""
    blocks = len(reads.sub_blocks(span))
    written = stacked_zeros(x, blocks, at_least_fp32(x.dtype))
    state = SpanState(x, None, written, jnp.zeros((), jnp.int32))
    return SpanReads((), None, None, state, span[0], reads.block_size, writes=writes)


def span_reads(module, reads: ResidualReads, span: tuple[int, int], run: tuple[int, int], fixed: tuple,
                entered, weights, *, capture: bool, replay: tuple[jax.Array, SpannedBundle] | None,
                writes: WriteSpec | None = None) -> SpanReads:
    """A later evaluation's sub-blocks of `run`, of its pass over `span`, as one scan of their period
    (`sub_block_runs`), opened at `entered`: each layer reads the stream's `fixed` sources (the block's input,
    the last estimate's offsets, the memory's read, the offsets of the sub-blocks before the run), the run's
    finished sub-blocks and its partial offset, its site's bias and weights `ω` placed at those slots of the
    run's last sub-block's count (`DepthAttention.anchored`, `ResidualReads.sources`), zero at the rest, which
    its read masks."""
    first, end = run
    blocks = len(reads.sub_blocks(run))
    # The pass's slots the run's reads take, every one its last layer's feed-forward would.
    laid = reads.source_slots(span, end - 1, mid=True)
    count = len(laid)
    assert count == len(fixed) + blocks, (count, len(fixed), blocks)
    keys = loop_keys(module, reads, None if run == span else laid)
    wide = at_least_fp32(entered.dtype)

    def row(site, layer: int, *, mid: bool = False):
        # Every slot's key, as every source's bias below is padded to every slot.
        tables = site.read_parameters(keys)
        slots = [laid.index(slot) for slot in reads.source_slots(span, layer, mid=mid)]
        if tables.bias is not None:
            # Each slot's bias its source's, zeros at the slots this layer reads none of: a gather of its
            # rows, placed as the bias is, its copies' stack's split among them (`sharding.over_replicas`),
            # which a scatter into unplaced zeros could not take on an Explicit mesh.
            held = np.zeros(count, bool)
            held[slots] = True
            source = np.zeros(count, np.int32)
            source[slots] = np.arange(len(slots))

            def padded(bias):
                return jnp.where(held[None, :, None], bias[:, source], jnp.zeros((), bias.dtype))

            tables = tables._replace(bias=over_replicas(padded, tables.bias))
        starts = np.zeros(count, np.float64)
        starts[slots] = site.anchored
        partial = jnp.asarray(float(mid or (layer - first) % reads.block_size > 0), wide)
        return tables, jnp.asarray(starts, wide), partial

    def collected(sites, *, mid: bool = False):
        held = sites[first - span[0]:end - span[0]]
        rows = [row(site, layer, mid=mid) for layer, site in zip(range(first, end), held, strict=True)]
        tables, starts, partial = jax.tree.map(lambda *each: jnp.stack(each), *rows)
        # `tables` stacks each layer on axis 0 for `jax.lax.scan`, placing `L` ahead of `Replicas.stack`'s
        # device axis (`[L, devices, r, D]`); `batched_fixed_scores` runs outside the scan and expects valid
        # `Replicas` with the device axis first (`[devices, L, r, D]`).
        batched_queries = over_replicas(
            lambda *each: jnp.stack(each), *(layer_tables.queries for layer_tables, _, _ in rows))
        return tables, starts, partial, batched_queries

    eps = module.loop_reads[0].norm_eps
    read_tables, read_starts, read_partial, read_queries = collected(module.loop_reads)
    if reads.sublayers:
        mid_tables, mid_starts, mid_partial, mid_queries = collected(module.loop_mid_reads, mid=True)
        # Coalesce attention and feed-forward fixed-source queries into one `batched_fixed_scores` pass so
        # each fixed source is read and RMS-normalized once per pass at 2x GEMM width (row 20922).
        both_queries = over_replicas(lambda a, b: jnp.concatenate([a, b], axis=0), read_queries, mid_queries)
        all_fixed = batched_fixed_scores(
            read_tables._replace(queries=both_queries), fixed, weights, eps=eps, scaled=reads.scaled)
        split = end - first
        read_fixed = None if all_fixed is None else all_fixed[:split]
        mid_fixed = None if all_fixed is None else all_fixed[split:]
        parameters = LayerRows(
            (read_tables, read_starts, read_partial, read_fixed),
            (mid_tables, mid_starts, mid_partial, mid_fixed),
        )
    else:
        read_fixed = batched_fixed_scores(
            read_tables._replace(queries=read_queries), fixed, weights, eps=eps, scaled=reads.scaled)
        parameters = LayerRows((read_tables, read_starts, read_partial, read_fixed), None)
    finished, written = stacked_zeros(entered, blocks, entered.dtype), stacked_zeros(entered, blocks, wide)
    state = SpanState(entered, finished, written, jnp.zeros((), jnp.int32))
    return SpanReads(
        fixed, weights, parameters, state, first, reads.block_size, eps, reads.scaled,
        reads.differential_attention, capture_bundle=capture, replay_record=replay, writes=writes)


def scans_reads(module) -> bool:
    """Beside what groups a pass's sub-blocks (`groups_sub_blocks`), no draw and no watched or captured read:
    a pass's alone. A decoder whose layers publish keys, values or selections (`provides`) scans its pass's
    sub-blocks too: a provider runs alone, and a scanned run's layers read what the layers before it left
    (`decoder_stack._run_store`)."""
    return (not module.is_initializing()
            and not any(watched_or_owned(site) for site in (*module.loop_reads, *module.loop_mid_reads)))
