"""An implicit loop's later-pass input (`dew.nn.backbones.decoder_stack.Loop.rule`): a rule of the block's
input `a` and the state `h` the pass before left, with parameters of its own, in place of the θ-method's
`a + θ⊙(h - a)` (`Loop.implicit`).

A rule declares its parameters (`PassRule.parameters`), which the decoder draws beside its θ, a row for each
later pass where θ holds one (`Loop.theta_passes`), and gives a pass's input from `a`, `h`, the pass's θ and
the pass's own rows of them (`PassRule.entered`). The loop's driver hands each pass its rows as it hands θ
its own, so a rule keeps the loop's scan, its exits, its recompute and its cut (`looping._preamble`). A rule
starts where the θ-method does: drawn, its parameters leave each pass's input `a + θ⊙(h - a)`, so a
decoder gaining it computes what it computed before training moves them."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
from flax import linen as nn


@dataclasses.dataclass(frozen=True)
class RuleParameter:
    """One parameter a rule declares for each later pass (`PassRule.parameters`): its `shape` a pass, and its
    initializer, at which the rule's pass input is the θ-method's."""

    shape: tuple[int, ...]
    init: Callable[..., jax.Array] = nn.initializers.zeros


class PassRule(ABC):
    """How an implicit loop's later pass enters its block (`Loop.rule`): a frozen dataclass, recorded with the
    loop, whose parameters (`parameters`) a decoder draws beside its θ, and whose `entered` gives a pass's
    input in place of `a + θ⊙(h - a)`. Drawn, its pass input is the θ-method's."""

    @abstractmethod
    def parameters(self, features: int) -> Mapping[str, RuleParameter]:
        """Its parameters for one later pass over states of `features` channels, by name: the decoder
        holds each as `loop_rule_<name>`, a row for each later pass where its θ holds one."""

    @abstractmethod
    def entered(self, injected: jax.Array, state: jax.Array, theta: jax.Array,
                params: Mapping[str, jax.Array]) -> jax.Array:
        """A later pass's input from the block's input `injected` (`a`), the state the pass before left
        (`h`), the pass's θ and its own `params` (`parameters`' rows for it), in `state`'s dtype."""


@dataclasses.dataclass(frozen=True)
class Matrix(PassRule):
    """`a + (h - a)(diag θ + Δ)`: the θ-method with a matrix `Δ` `[d, d]` of the pass's own mixing the
    channels of `h - a`, drawn at zero."""

    def parameters(self, features: int) -> Mapping[str, RuleParameter]:
        return {"delta": RuleParameter((features, features))}

    def entered(self, injected: jax.Array, state: jax.Array, theta: jax.Array,
                params: Mapping[str, jax.Array]) -> jax.Array:
        from .precision import at_least_fp32, float32_dot_general

        moved = state - injected
        wide = at_least_fp32(state.dtype)
        # Δ read at its storage's precision, its product formed there and cast to the state's dtype once: a
        # Δ a narrow stream does not hold (a float16 state's 1e5, which float32 storage holds) never reads
        # infinite, which the empty block's zero difference turned to NaN. Contracted as a flax layer's
        # product is (`float32_dot_general`): a CPU's float32 sums wide.
        mixed = float32_dot_general(moved.astype(wide), params["delta"].astype(wide),
                                    (((moved.ndim - 1,), (0,)), ((), ())))
        return injected + theta_moved(theta, moved) + mixed.astype(state.dtype)


def theta_moved(theta: jax.Array, moved: jax.Array) -> jax.Array:
    """`θ⊙(h - a)` in the difference's dtype, θ read in it where that dtype holds θ (the product as written,
    bit for bit), and where it does not (a float16 stream's θ of 1e5, which float32 storage holds) at θ's
    storage, rounded once: a θ never reads infinite, which a zero difference turned to NaN (row 15678)."""
    from .precision import at_least_fp32

    narrow = theta.astype(moved.dtype)
    held = jnp.isfinite(narrow)
    wide = at_least_fp32(moved.dtype)
    # The unheld θ zeroed before its product as well as after it: a backward through an infinite factor
    # would send `0 * inf` into the difference's gradient.
    return jnp.where(held, jnp.where(held, narrow, 0) * moved,
                     (theta.astype(wide) * moved.astype(wide)).astype(moved.dtype))
