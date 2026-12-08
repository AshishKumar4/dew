"""An attention epilogue's finish as a register epilogue takes it a tile at once (`rarely_settled`): each
row's sums times its total's inverse, `attention_algebra.finish`'s own where a row needs its checks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels.templates import after_walk, bodies
from dew.nn.kernels.templates.attention_algebra import Forward, Partial, expand, inverse


def settles_rarely(spec: Forward, state: Partial, *, initial: bool, hooked: bool) -> bool:
    """Whether a register epilogue's `finish` of `state` takes its quotient as `rarely_settled` does: a plain
    walk's own sums at its own maximum (no scale, no initial state, no drop), either under an output hook
    (applied past the quotient, where `settled_store` does not narrow) or unhooked with narrowing settled at
    the overflow midpoint alone (`Forward.registered`, `settled_store`), not rounded to odd an element."""
    return not (initial or state.scale is not None or spec.dropped != 1.0
                or (not hooked and spec.narrowed is not None and not spec.registered))


def _rare_verdict(spec: Forward, state: Partial, *, held: bool, hooked: bool) -> tuple[jax.Array, jax.Array]:
    """Row reciprocal `factor` and scalar rare-path predicate for `rarely_settled` and
    `rarely_settled_chunks`: true when any row's total lies outside fp32's normal range or any quotient
    reaches the hold/narrowing bound (or is NaN)."""
    factor = inverse(state.total)
    limits = (jnp.float32 if held else spec.largest,) if hooked else (jnp.float32 if held else spec.largest,
                                                                      spec.narrowed)
    bounds = [float(jnp.finfo(dtype).max) for dtype in limits if dtype is not None]
    bound = np.float32(min(bounds)) if bounds else np.float32(np.inf)
    total = jnp.abs(state.total)
    normal = (total >= np.float32(2.0 ** -126)) & (total <= np.float32(2.0 ** 126))
    # A row's largest quotient is its largest sum's product with the factor (rounding is monotone), so the
    # verdict holds no quotient beside the sums: the tile's products form inside the branch alone (both held
    # across the verdict slowed wide H100 forwards). Negating `< bound` also routes NaN rows to `finished()`.
    reaching = ~(jnp.max(jnp.abs(state.acc), axis=-1) * factor < bound)
    rows = ((total != 0) & ~normal) | reaching
    # A rare verdict (`after_walk.rare`): a count of the kernel's work, and a checker of its protocol,
    # read its common branch.
    return factor, after_walk.rare(jnp.any(rows))


def rarely_settled(spec: Forward, state: Partial, finished: Callable[[], jax.Array], *, held: bool,
                   hooked: bool = False) -> jax.Array:
    """`finish`'s quotient of `state` (`settles_rarely`'s) in a register epilogue, a tile at once: each row's
    sums times its total's inverse (`inverse`), the rounding a GPU's division takes (`div.full.f32`: the
    denominator's reciprocal, then its product; the same bits at a normal total, which a walk at its own
    maximum has, 1 to its keys); `finished()` (`finish` before any output hook) where some row's total is
    past fp32's normal range or some quotient reaches the largest its finish holds it within or settles at
    (`quotient`'s `held`, `settled_store`'s narrowing when unhooked), the tile's one verdict (`lax.cond`),
    and wherever the arithmetic flushes subnormals (`bodies.subnormals`: `quotient` keeps a subnormal ratio
    there, row 6302)."""
    def taken(*, flushing: bool) -> jax.Array:
        if flushing:
            return finished()
        factor, rare = _rare_verdict(spec, state, held=held, hooked=hooked)
        return jax.lax.cond(rare, finished, lambda: state.acc * expand(factor, state.acc))

    return bodies.subnormals(taken, state.acc.dtype)


def rarely_settled_chunks(spec: Forward, state: Partial, write: Callable[[Callable], None], *,
                          held: bool, hooked: bool = False) -> None:
    """Chunked register epilogue variant of `rarely_settled`: computes the tile's `(factor, rare)` verdict
    once on non-flushing arithmetic and invokes `write(resolve)` where `resolve(piece, finished)` yields a
    column chunk's quotient through `lax.cond`, or calls `finished()` directly when flushing."""
    def taken(*, flushing: bool) -> None:
        if flushing:
            write(lambda _piece, finished: finished())
            return
        factor, rare = _rare_verdict(spec, state, held=held, hooked=hooked)
        write(lambda piece, finished: jax.lax.cond(
            rare, finished, lambda: piece.acc * expand(factor, piece.acc)))

    bodies.subnormals(taken, state.acc.dtype)
