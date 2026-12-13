"""A walk's units of anchor (`Units`), a merge's chunk width (`chunk_width`) and the join of two double floats
at powers of two (`joined`), as a scaled contraction sums its bands."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp

from dew.algebra import scaled
from dew.nn.precision import power2, two_sum


@dataclasses.dataclass(frozen=True)
class Units:
    """A walk's units of anchor: its factor from a state's anchor `m` to another `M` is `exp(scale (m - M))`
    in the reals: a natural walk's (`compensated`, the accurate form's) `exp`, else a fold's (FlashAttention
    2's): `(m - M)` times `scale log2(e)` rounded through `exp2`, as its kernels weigh a key."""

    scale: float = 1.0
    compensated: bool = True


CHUNK = 8
"""The states a merge kernel reads a step at a time (`chunk_width`): a step's program and live set are a
chunk's, so no program grows with the states (the decode merge's kernel loaded its row's whole `[S, C]` and
unrolled every state, its compile 236 s at 64 slices and past 15 minutes at 256)."""


def chunk_width(states: int) -> int:
    """The states a merge kernel reads a step at a time for a row of `states`: `CHUNK`, or the least power of
    two holding a shorter row (a decode merge of four splits reads four, not eight)."""
    return min(CHUNK, 1 << max(states - 1, 0).bit_length())


_REACH = 1 << 23
"""The bound of every exponent `joined` places by (`dew.nn.precision.power2`)."""


def joined(a, b):
    """Two double floats at powers of two summed, `(high, low, exponent)`: each moved to the larger's power
    (exact, or beneath the larger's `u^2`), one compensated step of the two (`scaled.compensated_pair`: their
    high parts' sum exact, its error carried with their low parts), then renormalized (`two_sum`); a zero sum
    where both are. Which is live its high part's presence says, no exponent a sentinel: a live one at any
    int32 exponent is joined as itself."""
    def parted(high, low, exponent):
        # Its high part normalized (exact), its low part as it is beside its own exponent: moved once to the
        # larger's power (`power2`, one rounding), never first to its high part's, one shift where two were.
        moved = scaled.scaled(high)
        return moved.significand, low, exponent, exponent + moved.exponent

    a, b = parted(*a), parted(*b)
    live = [high != 0 for high, _, _, _ in (a, b)]
    top = jnp.where(live[0] & live[1], jnp.maximum(a[3], b[3]), jnp.where(live[0], a[3], b[3]))
    moved = [tuple(jnp.where(alive, power2(part, jnp.where(alive, shift - top, 0), reach=_REACH),
                             jnp.where(live[0] | live[1], 0, part))
                   for part, shift in ((high, normalized), (low, exponent)))
             for (high, low, exponent, normalized), alive in zip((a, b), live, strict=True)]
    high, low = two_sum(*scaled.compensated_pair(*moved[0], *moved[1]))
    return high, low, jnp.where(live[0] | live[1], top, 0)
