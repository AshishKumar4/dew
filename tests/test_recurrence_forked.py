"""A forked call's walk (`recurrence_forked.forked_steps`, `Chunk.loads`) at the documents' bound its table
gives: the walk the same whatever the bound past its row's documents (row 7952); and a forked call that reads
the memory entering its token or weighs its own write (RWKV6's, the delta rule's read before its update),
each document from its table slot's memory, on par with each document alone (row 6267)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_recurrence_chunk import (
    ADDITIVE,
    CHUNK,
    FORMED,
    HOOKS,
    assert_forked_on_par,
    chunk_on,
    entered_draw,
    entering_documents,
    narrowed_draw,
    transitioned,
)

from dew.nn.kernels import generation, recurrence, recurrence_chunk


@pytest.mark.parametrize('hooks', [HOOKS[4], ADDITIVE], ids=['the delta rule', 'an additive erase'])
def test_a_forked_walk_is_the_same_whatever_its_documents_bound(hooks):
    """A forked call (`Chunk.loads`) on the portable math with its table's documents bound at its own count
    and at its row's every token, the documents past its row taking no slot, storing none and writing no
    entry: its output and last memory bit for bit the same, the walk (`recurrence_forked.forked_steps`)
    stopping at the row's last segment at either bound (row 7952: a scan over the bound evaluated the chunk
    forms at every place past them, a 2048-token row of six documents 2080 windows against 38)."""
    operands = entering_documents(transitioned(hooks, entered_draw(hooks, 0, entries=True)[0], 0))
    extra = operands.query.shape[1] - operands.loads.shape[1]

    def bounded(x):
        """`x` `[B, D, ...]` with `extra` documents past its row, zero."""
        return jnp.pad(x, ((0, 0), (0, extra)) + ((0, 0),) * (x.ndim - 2))

    padded = dataclasses.replace(operands, **{name: bounded(getattr(operands, name)) for name in (
        'loads', 'stores', 'entry_key', 'entry_value', 'entry_weight')})
    run = jax.jit(functools.partial(chunk_on, 'xla', hooks, chunk_size=CHUNK))
    for found, expected in zip(jax.tree.leaves(run(padded)), jax.tree.leaves(run(operands)), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected), strict=True)


# Every draw in one task: its setup and compiles cost the task, its draws next to none.
@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.parametrize('hooks', [FORMED[10]], ids=str)
def test_a_forked_read_before_through_the_template_is_as_exact_as_each_document_alone(hooks):
    """Each document reads its loaded memory before its first delta update.
    Compare every operand's gradient with isolated documents and the float64 token truth.
    """
    assert_forked_on_par('mosaic_gpu', hooks, functools.partial(narrowed_draw, hooks),
                         f'mosaic_gpu {hooks} a forked call\'s documents, against each alone', seeds=8,
                         alone=True)


def test_a_forked_bonus_reads_the_loaded_state_and_writes_to_both_children():
    """Both children read the first document's stored state. The last child adds the
    original state, and all three write an independent entry before the first read.
    Pull back the three reads and the final state through the shared table.
    """
    hooks = recurrence.Hooks(decay="scalar", delta=False, reads="before", own_weight=True,
                             write_gate=True, skip=True)
    key = jnp.zeros((1, 3, 1, 64)).at[..., 0].set(1)
    given = jnp.zeros((1, 1, 2, 64, 64)).at[..., 0, 0].set(2)
    values = jnp.zeros((1, 3, 2, 64)).at[..., 0].set(jnp.arange(1, 4)[:, None])
    weights = jnp.broadcast_to(jnp.arange(1, 4, dtype=jnp.float32)[None, :, None], (1, 3, 2))

    def run(state, v, entry, own, skip):
        operands = recurrence_chunk.Chunk(
            key, key, v, log_decay=jnp.zeros(v.shape[:3]), beta=jnp.full(v.shape[:3], 0.5),
            firsts=jnp.array([[0, 1, 2]]), loads=jnp.array([[1, 2, 2]]), stores=jnp.array([[1, 0, 0]]),
            adds=jnp.array([[0, 0, 1]]), held=1, state=state, own=own, skip=skip, entry_weight=entry,
            entry_key=key[:, :, None], entry_value=jnp.zeros_like(v[:, :, None]).at[..., 0].set(1))
        out, final = chunk_on("mosaic_gpu", hooks, operands)
        return out[..., 0], final[..., 0, 0]

    with generation.routes() as routes:
        (out, final), back = jax.vjp(run, given, values, weights, jnp.full((2, 64), 0.5), -jnp.ones(2) / 2)
        dstate, dv, dentry, down, dskip = back((jnp.ones_like(out), jnp.ones_like(final)))
    assert any(route.kernel == "mosaic_gpu" and route.choice == generation.Choice.GATED_DELTA_RULE
               for route in routes)
    # Memory before each update is 3, 5.5, 8.5. Bonus and skip together add -v/4.
    np.testing.assert_array_equal(out[0].T, [[2.75, 5, 7.75]] * 2)
    np.testing.assert_array_equal(final, [[10, 10]])
    np.testing.assert_array_equal(dstate[..., 0, 0], 6)
    np.testing.assert_array_equal(dv[0, ..., 0].T, [[1.25, -0.25, 0.25]] * 2)
    np.testing.assert_array_equal(dentry[0].T, [[4, 1, 2]] * 2)
    np.testing.assert_array_equal(down[:, 0], [3, 3])
    np.testing.assert_array_equal(dskip, [6, 6])
    # The delta rule's in 16 bits, which its fast backward takes: a token's value gradient sums its write's
    # 1/2 through the final memory and a skip of 2^-11 - 1/2 in fp32, rounded once to 2^-11; each rounded
    # apart, the two sum to zero.
    delta = recurrence.Hooks(decay="scalar", delta=True, reads="before", skip=True)
    one = key[:, :1].astype(jnp.bfloat16)

    def single(v):
        out, final = chunk_on("mosaic_gpu", delta, recurrence_chunk.Chunk(
            one, one, v, log_decay=jnp.zeros(v.shape[:3]), beta=jnp.full(v.shape[:3], 0.5),
            state=jnp.zeros((1, 2, 64, 64)), skip=jnp.full(2, 2.0**-11 - 0.5)))
        return out[..., 0], final[..., 0, 0]

    (out, final), back = jax.vjp(single, values[:, :1].astype(jnp.bfloat16))
    (dv,) = back((jnp.ones_like(out), jnp.ones_like(final)))
    np.testing.assert_array_equal(dv[0, 0, :, 0].astype(np.float32), [2.0**-11] * 2)
