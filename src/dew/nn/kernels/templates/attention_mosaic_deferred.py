"""FlashAttention 3's forward step on a register family (`attention_mosaic_forward`'s deferring walk,
`_Program.deferred`): each step's weighted values issued under the next step's logits and softmax."""

from collections.abc import Callable

import jax

from dew.nn.kernels.templates import attention_algebra as algebra, mosaic
from dew.nn.kernels.templates.attention_mosaic_program import _Program


def step(program: _Program, spec: algebra.Forward, scored: Callable, q, index, slots, carry, accumulators, *,
         dot: Callable, interpret: bool, pingpong=None) -> tuple:
    """A deferring walk's step (`_Program.deferred`, FlashAttention 3's intra-warpgroup overlap): its logits
    issued, then the step before's weighted values from the weights it carries (`carry[-1]`) and that step's
    values' slot (`Slots.previous`), the logits read while that product runs on (`Family.product_with`'s
    `between`), its softmax under it; the product retired before the sums' rescale, and the step's weights
    carried to the next step's, the walk's last ones the drain's (`drained`). No accumulator a product in
    flight writes is read, no second fp32 logits tile held. With `pingpong` (`attention_mosaic_forward.
    _PingPong`) it issues both products in its turn, taken once its key tile is in and given once both are
    issued: its partner's softmax runs under them, FlashAttention 3's two overlaps together."""
    family, tiles = program.family, program.tiles
    (acc,), weights = accumulators, carry[-1]
    issued_into = []  # the sums the step before's product was issued into (a value where interpreted)

    def issued():
        keys = slots["keys"].transpose((1, 0))
        prev_values = slots.previous("values")

        def deferred():
            # The sums a value only where interpreted: a scoped walk's accumulator is a ref issued into in
            # place, which the logits' scope returns none of.
            sums = family.deferred_products(acc, weights, prev_values)
            if pingpong is not None:
                pingpong.give()
            return sums if isinstance(sums, jax.Array) else None

        if pingpong is not None:
            pingpong.take()
        sums, logits = family.product_with(q, keys, (tiles.block_q, tiles.block_k), deferred)
        issued_into.append(acc if sums is None else sums)
        return logits

    _, coords, logits, products = scored(index, slots, product=issued)
    taken = []

    def accumulate(sums, scale, parts, value):
        # Its weighted values retired (a rescale waits on them), then scaled; its weights carried.
        del value
        if scale is None:
            family.settled()
        else:
            sums = family.rescaled_products(sums, scale, (), None, interpret)
        taken.extend(parts)
        return sums

    unread = algebra.Operand((tiles.block_k, acc.shape[-1]), weights.dtype, lambda: None)
    keys = algebra.Keys(coords, logits, unread, dot, family.accumulating(
        mosaic.declared_into(program.products, "sums"), slots, accumulate), products, None)
    state = algebra.plain_step(spec, algebra.imported((issued_into[0], *carry[:-1])), keys)
    (weighed,) = taken
    return (*algebra.exported(state)[1:], weighed), (state.acc,)


def drained(family: mosaic.Family, slots, carry, accumulators) -> tuple:
    """A deferring walk's drain (`Family.walk`'s `drain`): its last step's weighted values issued from the
    weights it carries and that step's values' slot."""
    (acc,) = accumulators
    return carry, (family.deferred_products(acc, carry[-1], slots.previous("values")),)
