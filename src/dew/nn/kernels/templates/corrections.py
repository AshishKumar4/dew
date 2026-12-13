"""A walk's rescales of the sums it keeps by each step's factor (FlashAttention 4's correction). Where a
family keeps them in tensor memory and its launch holds one program a multiprocessor anyway
(`mosaic.Issuer.corrects`), a warpgroup of their own (`CORRECTION`) takes each step's factor from the consumer
through an `AsyncRef` (`factors`) and rescales them there, off the softmax's path; elsewhere the consumer
rescales them itself (`rescaled`): in place in tensor memory, a block of columns at a time, or its own
value in registers (an sm90 consumer's, either of a ping-pong pair's), as no other warpgroup can reach
them."""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from dew.nn.kernels.templates import handoffs, resources

CORRECTION = handoffs.Role("correction", 1, weight=0.5)
"""The correction warpgroup's role (row 5368): a step's factor taken and the kept sums rescaled by it."""

RESCALED_COLUMNS = 32
"""The sums' columns a rescale in tensor memory takes by a factor at once (a row's 32 a thread, beside the
step's logits and weights)."""


def factors(rows: int) -> handoffs.Buffers:
    """The hand-off of a step's factor, a row's each, from the consumer to the correction warpgroup: two
    buffers, a step's turn each, given back once read; tensor-core ordered, as the step's weights the
    consumer wrote in tensor memory before it reach the issuer through the correction's publish."""
    return handoffs.Buffers(2, (rows,), jnp.float32, tensor_core=True)


def residency_free(consumers: int, tmem_columns: int, tmem_limit: int) -> bool:
    """Whether a launch of `consumers` whose products hold `tmem_columns` of `tmem_limit` takes the correction
    warpgroup at no cost to its residency: one consumer, and its rounded tensor-memory allocation already
    holding a multiprocessor to one CTA (the rule each family's `corrects` keeps its sums' rescales by)."""
    if not (consumers == 1 and 0 < tmem_columns <= tmem_limit):
        return False
    return tmem_limit // resources.tensor_memory_allocated(tmem_columns) <= 1


def joined(family, consumers: int, tmem_columns: int, tmem_limit: int) -> handoffs.Joined:
    """The correction warpgroup `family`'s launch joins (`handoffs.Schedule.joined`), or none: one where it
    corrects (`corrects`), whatever the family."""
    return ((CORRECTION, 1),) if family.corrects(consumers, tmem_columns, tmem_limit) else ()


def rescaled(family, acc, scale: Callable[[jax.Array], jax.Array]):
    """`acc`, sums kept across a walk, taken by `scale`: in place in tensor memory a block of
    `RESCALED_COLUMNS` at a time where the family keeps them there (`keeps_sums`, `update`), returning the
    accumulator itself; else the consumer's own value scaled in its registers."""
    if not family.keeps_sums(acc.shape[1]):
        return scale(acc)
    for column in range(0, acc.shape[1], RESCALED_COLUMNS):
        family.update(acc, scale, first=column, columns=min(RESCALED_COLUMNS, acc.shape[1] - column))
    return acc
