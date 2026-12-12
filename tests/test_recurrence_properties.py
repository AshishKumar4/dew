"""Packed calls split inside a document and a chunk, checked against the unsplit call."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import pytest
from reference_error import assert_as_exact
from test_recurrence_chunk import (
    FORMED,
    HOOKS,
    MOST_DOCUMENTS,
    ROWS,
    _bf16,
    chunk_on,
    draw,
    formed,
    token_by_token,
)

from dew.nn.kernels.recurrence_chunk import Chunk

pytestmark = pytest.mark.kernel

SEEDS = 8

TEMPLATE_SPLIT = 30
"""Where the template's call is split: inside a chunk and inside a document of either row, the second call
starting off the chunks' grid."""

def _drawn(hooks, length):
    def drawn(seed):
        (operands,) = draw(hooks, packed=True, seed=seed, length=length)
        return (_bf16(operands, 'beta'),)

    return drawn


def _timed(operands: Chunk, length: int, span: slice) -> Chunk:
    """`operands`' tokens in `span`: every field laid `[rows, length, ...]`, the rest as they are."""
    return dataclasses.replace(operands, **{
        field.name: value[:, span] for field in dataclasses.fields(operands)
        if (value := getattr(operands, field.name)) is not None and getattr(value, "ndim", 0) >= 2
        and value.shape[:2] == (ROWS, length)})


def split(kernel: str, hooks, at: int, length: int, **bound):
    """The call as two: its first `at` tokens, then the rest entering the first's final memory, outputs
    joined."""
    def run(operands: Chunk):
        first, entered = chunk_on(kernel, hooks, _timed(operands, length, slice(None, at)), **bound)
        rest = dataclasses.replace(_timed(operands, length, slice(at, None)), state=entered)
        second, final = chunk_on(kernel, hooks, rest, **bound)
        return jnp.concatenate([first, second], axis=1), final

    return run


def the_template_carried_across_a_split_is_the_whole_recurrence(hooks):
    """The template's 16-bit call over packed documents split at `TEMPLATE_SPLIT` into two, the second
    entering the first's final memory, interpreted: its output and final memory on par with the call whole.
    Its numbers are the run's fast forms', at the default product precision they round at (`formed`; the
    suite's lanes configure 'highest'): an l2 norm hands the rule fp32 queries and keys, whose products the
    template rounds there. Each call takes the layer's document bound, which either piece's documents are
    within (`MOST_DOCUMENTS`); the unbounded layout's witnesses are test_recurrence_chunk's and
    test_recurrence_mosaic's."""
    length, at = 70, TEMPLATE_SPLIT
    bound = {"max_segments": MOST_DOCUMENTS}
    whole = functools.partial(chunk_on, "mosaic_gpu", hooks, **bound)
    assert_as_exact(jax.jit(formed("fast", split("mosaic_gpu", hooks, at, length, **bound))),
                    jax.jit(formed("fast", whole)), _drawn(hooks, length),
                    f"the template, {hooks}, packed, split at {at}", seeds=SEEDS,
                    truth_fn=functools.partial(token_by_token, hooks))


# The template's split interpreted, a form a check-1 site of its own, its draws in one map task: a task's
# setup and compiles outweigh a draw (at two drawn splits a form, Kimi's ran past a task's bound).
@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_the_gated_delta_nets_split_on_the_template_is_its_whole_call_interpreted():
    """`the_template_carried_across_a_split_is_the_whole_recurrence`: the gated delta net's gates and l2
    norm."""
    the_template_carried_across_a_split_is_the_whole_recurrence(FORMED[0])


@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_kimi_delta_attentions_split_on_the_template_is_its_whole_call_interpreted():
    """`the_template_carried_across_a_split_is_the_whole_recurrence`: the delta rule with a decay a key
    dimension."""
    the_template_carried_across_a_split_is_the_whole_recurrence(HOOKS[8])


