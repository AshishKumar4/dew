"""Dew: a later residual-read pass's sub-blocks, one period of a looped block's layers repeated, run as one
scan whose reverse holds each sub-block's offset once (`spanned_run`).

Each sub-block reads the stream's fixed sources and the pass's finished sub-blocks' offsets
(`SpanState.finished`, `[blocks, ...]`), which the scan carries. JAX's reverse of a scan keeps what each
iteration's derivative reads of it, every source at each iteration: n times n sources of a pass of n
sub-blocks, and the carried offsets copied at each write. Here the forward keeps the stream each sub-block
opened at and the pass's finished offsets, once. The reverse walks back from the last sub-block: each one's
finished offsets are the final ones before its own slot and the initial ones from it, each slot written by
its own sub-block alone, so they are rebuilt exactly; its derivative is its own, recomputed (`jax.vjp`),
as a full rung recomputes a layer; and the finished offsets' cotangents gather in one buffer the walk writes
in place, each slot's reaching its own sub-block's output, and the initial buffer's the slots read before
they are written. Its forward mode and every order above the first are the plain scan's (`Statement`'s
meaning)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core.scope import CollectionFilter
from jax.custom_derivatives import zero_from_primal

from ..attention_residuals import SpanCarry, SpanReads, SpanState, span_reading
from ..derivatives import Realization, Statement, bind
from ..programs import holes
from ..sharding import scanned_run, stored_at
from .decoder_block import scanned_remat


def spanned_run(run: nn.Module, carry: SpanCarry, bank: SpanReads, rows, *, attention_metadata, first: int,
                period: int) -> SpanCarry:
    """`carry`'s stream through `run`'s repeats of its `period` of layers from `first`, each a sub-block
    reading `bank`'s reads over the pass's finished offsets at its row of `rows` (`SpanReads.reading`), as
    the run's scan steps them (`decoder_stack._scanned_runs`), bound with the write-once reverse (the
    module's docstring): the stream past the last sub-block and the state past it, each sub-block's offset
    written in the state's dtypes (`SpanState.closed`'s). What the layers sow, each sub-block's (a caller's
    capture of their states among it), is stacked on the run's iteration axis, as the run's scan stacks it.
    The reverse reaches every operand a sub-block's derivative moves: what it sows takes its own cotangent
    (a router's scores a balance loss reads), and the metadata's floats (a cross-attention's context) sum
    theirs over the sub-blocks."""
    held = run.variables
    weights = held["params"]
    others = {name: tree for name, tree in held.items() if name != "params"}
    count = jax.tree.leaves(weights)[0].shape[0]
    keys = jax.random.split(run.make_rng("dropout"), count) if run.has_rng("dropout") else None
    sowing = _sowing(run)
    alone, path, state = run.clone(parent=None), run.path, carry.state
    assert state.finished is not None, "a first pass's sub-blocks read no finished offsets"
    arrays, metadata_of = holes(attention_metadata, lambda leaf: isinstance(leaf, jax.Array | np.ndarray))

    def sub_block(weights_i, others_i, key_i, row_i, opened, finished, index, fixed, row_weights, metadata):
        reads = span_reading(bank, fixed, row_weights, opened, finished, index, row_i)
        rngs = None if key_i is None else {"dropout": key_i}
        # Applied over its own row, the run's parameters stored where the run is (`stored_at`), at its
        # layers (`scanned_run`), as `decoder_stack._updated_in_backward` applies a run's layer; bound, not
        # applied, so the caller's capture of its layers' states takes it (`decoder_stack._applied`).
        with scanned_remat(), scanned_run(path, first, period), stored_at(*path):
            bound = alone.bind({"params": weights_i, **others_i}, rngs=rngs, mutable=sowing)
            out = bound(opened, train=True, decode=False, kv_store=None, per_layer_input=None,
                        attention_metadata=metadata_of(metadata), prior_bank=reads)
        # What it sowed, its parameters, which it writes none of, apart.
        return out, {name: tree for name, tree in bound.variables.items()
                     if name != "params" and bound.is_mutable_collection(name)}

    def scanned(weights, others, keys, rows, stream, initial, fixed, row_weights, metadata, *, keeping: bool):
        def step(carried, xs):
            opened, finished = carried
            index, weights_i, others_i, key_i, row_i = xs
            out, sown = sub_block(weights_i, others_i, key_i, row_i, opened, finished, index, fixed,
                                  row_weights, metadata)
            finished = jax.lax.dynamic_update_index_in_dim(
                finished, (out - opened).astype(finished.dtype), index, 0)
            written = out.astype(state.written.dtype) - opened.astype(state.written.dtype)
            return (out, finished), (written, sown, opened if keeping else None)

        (stream, finished), (written, sown, opened) = jax.lax.scan(
            step, (stream, initial), (jnp.arange(count, dtype=jnp.int32), weights, others, keys, rows))
        return (stream, finished, written, sown), opened

    def value(weights, others, keys, rows, stream, initial, fixed, row_weights, metadata):
        return scanned(weights, others, keys, rows, stream, initial, fixed, row_weights, metadata,
                       keeping=False)[0]

    def forward(weights, others, keys, rows, stream, initial, fixed, row_weights, metadata):
        out, opened = scanned(weights, others, keys, rows, stream, initial, fixed, row_weights, metadata,
                              keeping=True)
        return out, (opened, out[1])

    spanned = bind(Statement("test_a_residual_read_pass_holds_every_order_through_its_span", meaning=value),
                   Realization(value, forward=forward, pulled=functools.partial(_pulled, sub_block, count)))
    stream, finished, written, sown = spanned(weights, others, keys, rows, carry.stream, state.finished,
                                              bank.fixed, bank.weights, arrays)
    for name, tree in sown.items():
        for key, subtree in tree.items():
            run.put_variable(name, key, subtree)
    return SpanCarry(stream, SpanState(stream, finished, written, jnp.asarray(count, jnp.int32)))


def _pulled(sub_block, count: int, saved, operands, cotangent, live) -> tuple:
    """`spanned_run`'s reverse over its `count` sub-blocks, each `sub_block` recomputed (the module's
    docstring): every live operand's cotangent, its leaves in the operands' order."""
    opened_all, final = saved
    weights, others, keys, rows, stream, initial, fixed, row_weights, metadata = operands
    d_stream, d_final, d_written, d_sown = cotangent
    sdt = stream.dtype
    slot = jnp.arange(count).reshape(-1, *(1,) * (final.ndim - 1))
    # The metadata a sub-block reads that a derivative moves (a cross-attention's context), and what its
    # sub-blocks sow each its own cotangent, a placeholder where a value takes none (an integer's).
    moving = [place for place, leaf in enumerate(metadata) if _differentiable(leaf)]
    d_sown = jax.tree.map(
        lambda leaf: leaf if _differentiable(leaf) else jnp.zeros((count,), jnp.float32), d_sown)

    def back(carried, xs):
        d_out, d_finished, d_initial, d_fixed, d_row_weights, d_moving = carried
        index, weights_i, others_i, key_i, row_i, opened, d_sown_i = xs
        before = slot < index
        # Its finished offsets, as the forward held them when it read them: the final ones before its
        # own slot, each written by its own sub-block alone, and the initial ones from it.
        finished = jnp.where(before, final, initial)
        # Its output's cotangent: the next sub-block's input's, its slot's of the finished offsets
        # (`(out - opened).astype(...)`) and its written offset's.
        own = jax.lax.dynamic_index_in_dim(d_finished, index, 0, keepdims=False).astype(sdt)
        mine = jax.lax.dynamic_index_in_dim(d_written, index, 0, keepdims=False).astype(sdt)

        def run_i(weights_i, row_i, opened, finished, fixed, row_weights, read):
            held = list(metadata)
            for place, leaf in zip(moving, read, strict=True):
                held[place] = leaf
            return sub_block(weights_i, others_i, key_i, row_i, opened, finished, index, fixed,
                             row_weights, held)

        (_, sown), pull = jax.vjp(run_i, weights_i, row_i, opened, finished, fixed, row_weights,
                                  [metadata[place] for place in moving])
        # What it sowed takes its own cotangent (a router's scores a balance loss reads).
        d_sown_i = jax.tree.map(lambda value, cotangent: cotangent.astype(value.dtype)
                                if _differentiable(value) else zero_from_primal(value), sown, d_sown_i)
        d_weights_i, d_row_i, d_opened, d_read, d_fixed_i, d_row_weights_i, d_moving_i = pull(
            (d_out + own + mine, d_sown_i))
        carried = (d_opened - own - mine,
                   d_finished + jnp.where(before, d_read, jnp.zeros_like(d_read)),
                   d_initial + jnp.where(before, jnp.zeros_like(d_read), d_read),
                   jax.tree.map(jnp.add, d_fixed, d_fixed_i),
                   jax.tree.map(jnp.add, d_row_weights, d_row_weights_i),
                   jax.tree.map(jnp.add, d_moving, d_moving_i))
        return carried, (d_weights_i, d_row_i)

    start = (d_stream, d_final, jnp.zeros_like(initial), jax.tree.map(jnp.zeros_like, fixed),
             jax.tree.map(jnp.zeros_like, row_weights),
             [jnp.zeros_like(metadata[place]) for place in moving])
    steps = (jnp.arange(count, dtype=jnp.int32), weights, others, keys, rows, opened_all, d_sown)
    (d_stream, _, d_initial, d_fixed, d_row_weights, d_moving), (d_weights, d_rows) = jax.lax.scan(
        back, start, steps, reverse=True)
    # The metadata's cotangents, the moving leaves' summed over the sub-blocks, every other's zero.
    d_metadata = [zero_from_primal(leaf) for leaf in metadata]
    for place, summed in zip(moving, d_moving, strict=True):
        d_metadata[place] = summed
    # Each operand's cotangent, its leaves in the operands' order, those of the `live` leaves returned.
    formed = (d_weights, _zeros(others), _zeros(keys), d_rows, d_stream, d_initial, d_fixed,
              d_row_weights, d_metadata)
    leaves = jax.tree.leaves(formed)
    return tuple(leaves[index] for index in live)


def _sowing(run: nn.Module) -> CollectionFilter:
    """The collections a layer applied alone may write (`spanned_run`), as the run's call may write them;
    none (an empty filter) where it writes none, so the apply returns what it wrote either way."""
    assert run.scope is not None, "a bound run's"
    mutable = run.scope.mutable
    return [] if mutable is False else mutable


def _differentiable(leaf) -> bool:
    """Whether a derivative moves `leaf`: a float's, an integer's or a boolean's not."""
    return jnp.issubdtype(leaf.dtype, jnp.inexact)


def _zeros[T](operand: T) -> T:
    """An operand's zero cotangent, its leaves' (`zero_from_primal`)."""
    return jax.tree.map(zero_from_primal, operand)


__all__ = ["spanned_run"]
