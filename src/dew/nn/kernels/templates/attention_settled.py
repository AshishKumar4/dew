"""An attention epilogue's finish as a register epilogue takes it a tile at once (`rarely_settled`): each
row's sums times its total's inverse, `attention_algebra.finish`'s own where a row needs its checks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels.templates import after_walk, bodies
from dew.nn.kernels.templates.attention_algebra import Forward, Partial, expand, inverse


def settles_rarely(spec: Forward, state: Partial, *, initial: bool, hooked: bool) -> bool:
    """Whether a register epilogue's `finish` of `state` takes its output as `rarely_settled` does: a plain
    walk's own sums at its own maximum (no scale, no initial state, no drop) whose output no hook takes, its
    narrowing settled at the overflow midpoint alone where it narrows (`Forward.registered`,
    `settled_store`), not rounded to odd an element."""
    return not (hooked or initial or state.scale is not None or spec.dropped != 1.0
                or (spec.narrowed is not None and not spec.registered))


def rarely_settled(spec: Forward, state: Partial, finished: Callable[[], jax.Array], *, held: bool
                   ) -> jax.Array:
    """`finish`'s output of `state` (`settles_rarely`'s) in a register epilogue, a tile at once: each row's
    sums times its total's inverse (`inverse`), the rounding a GPU's division takes (`div.full.f32`: the
    denominator's reciprocal, then its product, ptxas's sequence in M-NA-120's SASS; the same bits at a
    normal total, which a walk at its own maximum has, 1 to its keys); `finished()` (`finish`'s own) where
    some row's total is past fp32's normal range or some quotient reaches the largest its finish holds it
    within or settles at (`quotient`'s `held`, `settled_store`'s narrowing), the tile's one verdict
    (`lax.cond`), and wherever the arithmetic flushes subnormals (`bodies.subnormals`: `quotient` keeps a
    subnormal ratio there, row 6302). Its finish took a quotient four instructions an element and its holding
    and settling a dozen more (an H100's d128 forward's epilogue 2,049 instructions a warp against
    FlashAttention 3's 957, M-NA-120); this a product and its row's reduction, its output's bits finish's
    (M-NA-127: the nine H100 cells' outputs' SHA-256 the same)."""
    def taken(*, flushing: bool) -> jax.Array:
        if flushing:
            return finished()
        factor = inverse(state.total)
        bounds = [float(jnp.finfo(dtype).max) for dtype in (jnp.float32 if held else spec.largest,
                                                                spec.narrowed) if dtype is not None]
        bound = np.float32(min(bounds)) if bounds else np.float32(np.inf)
        total = jnp.abs(state.total)
        normal = (total >= np.float32(2.0 ** -126)) & (total <= np.float32(2.0 ** 126))
        # A row's largest quotient its largest sum's product with the factor (a rounding is monotone), so the
        # verdict holds no quotient beside the sums: the tile's products formed in its branch alone (both
        # held across the verdict, an H100's d128 training forward ran 11% longer, d256's 13%, M-NA-127/128).
        reaching = jnp.max(jnp.abs(state.acc), axis=-1) * factor >= bound
        rows = ((total != 0) & ~normal) | reaching
        # A rare verdict (`after_walk.rare`): a count of the kernel's work, and a checker of its protocol,
        # read its common branch.
        return jax.lax.cond(after_walk.rare(jnp.any(rows)), finished,
                            lambda: state.acc * expand(factor, state.acc))

    return bodies.subnormals(taken, state.acc.dtype)
