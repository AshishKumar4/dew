"""A causal depthwise short convolution added back to its own input at one site of a layer (`ShortConvSite`):
`(conv(x) + x) / sqrt(k + 1)` over the last `k` tokens, its taps static or, with a dynamic input,
static plus per-token taps a projection of that input gives a head (`/ sqrt(2k + 1)`), each site its own
decode history (Inkling 2's attention's keys, values and output and its MoE's output,
modeling_inkling2_loop.py:266-442; theme M71), a ring of its last inputs (`dew.nn.history_ring`). The static
convolution of a whole sequence is the linear layers' own (`dew.nn.linear.held_conv1d`, the short-conv kernels
where they run); the dynamic one is the portable arithmetic, a window of the last `k` inputs times each
token's taps, masked as the static one is; and so is a decode step's of either kind, whose few tokens read
their windows where the ring holds them.
"""

from __future__ import annotations

import dataclasses
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.layout import Coordinates
from dew.mesh import whole_along
from dew.nn.dense import Dense
from dew.nn.history_ring import RING_DOCUMENTS, read_ring, ring_spec, write_ring
from dew.nn.inputs import PLAIN_CALL, MixerCall, coordinates_of
from dew.nn.kernels.short_conv import preactivation, tap_rows
from dew.nn.kv_cache import (
    CURSOR,
    RING,
    STAGED,
    CacheSpec,
    Opening,
    cache_positions,
    cache_variables,
    compute_dtype,
    decode_tokens,
    is_staged,
)
from dew.nn.linear import DepthwiseConv1d, conv_windows, held_conv1d, real_inputs
from dew.nn.precision import at_least_fp32, float32_dot_general
from dew.nn.scatter import token_placed


@dataclasses.dataclass(frozen=True)
class ShortConvs:
    """An attention layer's causal short convolutions (`ShortConvSite`) of its projected keys and values,
    before their head clip and norm, each `kernel` taps, with per-token dynamic taps a key head where
    `dynamic` (Inkling 2's global layers' `k_sconv`, `v_sconv`)."""

    kernel: int = 4
    dynamic: bool = False

    def __post_init__(self):
        if self.kernel < 2:
            raise ValueError(f"a short convolution reads the token before its own too, got {self.kernel}")


class ShortConvSite(nn.Module):
    """`(conv(x) + x) / sqrt(kernel + 1)` of `x` `[B, T, features]`, its causal depthwise taps `conv` (no
    bias, `conv/weight` `[features, 1, kernel]`), in at least fp32 and returned in `x`'s dtype. With
    `dynamic_heads`, each token's taps add a projection of the call's dynamic input (`dynamic`, bias-free,
    `[heads * kernel]` a token) shared by each head's `features // heads` channels, and the sum divides by
    `sqrt(2 * kernel + 1)` instead. A padding token's input convolves as zero and packed documents apart;
    a cached call convolves behind the site's history, a ring of its last `kernel` inputs. Every tap
    is in convolution order, the last the token itself (`causal_conv1d`'s), the dynamic projection's too;
    a source holding them by lag, the first the token itself (Inkling 2's dynamic sites), reverses them on
    import."""

    # It reads a call's forks and a server's admitted rows to refuse them (`decoder_refusals` refuses them
    # first, before routing picks either path).
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})

    features: int
    kernel: int = 4
    dynamic_heads: int | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """The site's decode history for `rows` rows: a ring of its last `kernel` inputs (`ring_spec`)."""
        return ring_spec(rows, self.kernel, self.features, compute_dtype(self, self.dtype))

    @nn.compact
    def __call__(self, x: jax.Array, call: MixerCall = PLAIN_CALL, dynamic_input: jax.Array | None = None
                 ) -> jax.Array:
        batch, length, _ = x.shape
        if (dynamic_input is None) != (self.dynamic_heads is None):
            raise ValueError("a site with dynamic taps reads their input, and one without reads none")
        if self.dynamic_heads is not None and self.features % self.dynamic_heads:
            raise ValueError(f"a site's dynamic taps are shared by each of its {self.dynamic_heads} heads' "
                             f"channels, which divide its {self.features}")
        conv = DepthwiseConv1d(features=self.features, kernel=self.kernel, use_bias=False, name='conv')
        tokens = coordinates_of(call.metadata, batch, length)
        if tokens.forks is not None:
            raise ValueError("a short convolution reads each document's own inputs, and a forked document's "
                             "first tokens would read none of its parent's: run each fork as its own row")
        if call.metadata is not None and call.metadata.admitted is not None:
            raise ValueError("a short convolution's history is its row's, and a server's mixed step packs "
                             "several requests' tokens in one: serve this layer by the dense cache")
        taps, _ = conv()
        own = None
        if dynamic_input is not None and self.dynamic_heads is not None:
            own = Dense(self.dynamic_heads * self.kernel, use_bias=False, dtype=self.dtype,
                        precision=self.precision, dot_general=float32_dot_general,
                        kernel_axes=('embed', 'linear'), name='dynamic')(dynamic_input)
        wide = at_least_fp32(x.dtype)
        scale = math.sqrt((self.kernel if own is None else 2 * self.kernel) + 1)
        if call.decode:
            return self._cached(x, taps, own, tokens, scale)
        convolved = self._sequence(x, taps, own, tokens, None)[0]
        return ((jnp.asarray(convolved, wide) + x.astype(wide)) / scale).astype(x.dtype)

    @nn.nowrap
    def _cached(self, x, taps, own, tokens: Coordinates, scale: float) -> jax.Array:
        """`x` convolved behind the site's ring, which then holds its real tokens. A decode call's few
        (`decode_tokens`) are read beside the ring (`_step`): a lone token once it is written, so the write
        lies where the ring does, a staged call's before any is, its real ones kept in `STAGED` in order, with
        their documents where packed, until each row takes its own (`staged_steps.committed`). A longer
        call's sequence convolves behind the ring's entries in
        order, and writes the ones it leaves (`_sequence`). A call that opens the cache writes none."""
        batch, length, _ = x.shape
        before = (self.get_variable('cache', CURSOR) if self.has_variable('cache', CURSOR)
                  else jnp.zeros((batch,), jnp.int32))
        places = cache_positions(self, batch, length, tokens.valid)
        opening = isinstance(cache_variables(self, {RING: self.cache_spec(batch)[RING]})[RING], Opening)
        ring = self.get_variable('cache', RING)
        # The places of the tokens a window reads before its own, from a count of tokens.
        behind = jnp.arange(1 - self.kernel, 0, dtype=jnp.int32)
        if decode_tokens(decode=True, length=length, forks=None, admitted=None):
            if is_staged() and not opening:
                entries, documents = real_inputs(x, tokens.valid, tokens.segments,
                                                 right_padded=tokens.right_padded)
                self.put_variable(STAGED, RING, entries.astype(compute_dtype(self, self.dtype)))
                if documents is not None:
                    self.put_variable(STAGED, RING_DOCUMENTS, documents)
            elif not opening:
                ring = write_ring(ring, x, places)
                self.put_variable('cache', RING, ring)
            return self._step(x, read_ring(ring, before[:, None] + behind), taps, own, tokens, scale)
        convolved, left = self._sequence(x, taps, own, tokens, read_ring(ring, before[:, None] + behind))
        if not opening:
            count = before + jnp.sum(places >= 0, axis=1, dtype=jnp.int32)
            self.put_variable('cache', RING, write_ring(ring, left, count[:, None] + behind))
        wide = at_least_fp32(x.dtype)
        return ((jnp.asarray(convolved, wide) + x.astype(wide)) / scale).astype(x.dtype)

    @nn.nowrap
    def _step(self, x, history, taps, own, tokens: Coordinates, scale: float) -> jax.Array:
        """A decode call's few tokens `x` `[B, S, D]` convolved behind `history` `[B, kernel - 1, D]`, in at
        least fp32: each token's window (`conv_windows`, by whose rules a gap, a padding slot and another
        packed document read) summed tap by tap as every conv path sums it (`preactivation`),
        in the pass that forms the site's output, no stream of the row written for a launch to read. The
        projection that made `x` stays out of that pass (`held_conv1d`'s barrier), including its skip-add
        widening so upstream projections keep a single narrow output."""
        batch, length, features = x.shape
        wide = at_least_fp32(x.dtype)
        read = whole_along(jax.lax.optimization_barrier(x), 1)
        # A lone token's document is its history's, and its row's real slots come first.
        lone = length == 1
        windows, _ = conv_windows(read, self.kernel, tokens.valid, history.astype(x.dtype),
                                  segments=None if lone else tokens.segments,
                                  right_padded=lone or tokens.right_padded)
        rows = tap_rows(taps).astype(wide)
        weights = [rows[:, at] for at in range(self.kernel)]
        if own is not None:
            heads = self.dynamic_heads
            assert heads is not None, "dynamic taps are a dynamic site's"
            own = whole_along(own, 1).astype(wide).reshape(batch, length, heads, 1, self.kernel)
            weights = [(each.reshape(heads, features // heads) + own[..., at]).reshape(x.shape)
                       for at, each in enumerate(weights)]
        convolved = preactivation([windows[..., at].astype(wide) for at in range(self.kernel)], weights, None)
        return token_placed(((convolved + read.astype(wide)) / scale).astype(x.dtype), x)

    @nn.nowrap
    def _sequence(self, x, taps, own, tokens: Coordinates, history) -> tuple[jax.Array, jax.Array]:
        """`x` convolved behind `history` (None for none) in at least fp32, and the last `kernel - 1` inputs
        the next call reads, in order: by the static `taps` (`held_conv1d`), or by those plus each token's
        `own` (the `dynamic` projection of the dynamic input, a head's shared by its channels) over the same
        windows (`conv_windows`), so either reads padding, gaps, packed documents and a held history by one
        set of rules."""
        batch, length, features = x.shape
        heads, k, wide = self.dynamic_heads, self.kernel, at_least_fp32(x.dtype)
        if own is None:
            convolved, left = held_conv1d(x, taps, tokens.valid, history, segments=tokens.segments,
                                          right_padded=tokens.right_padded, dtype=wide, activation=False)
            return jnp.asarray(convolved), jnp.asarray(left)
        assert heads is not None, "dynamic taps are a dynamic site's"
        windows, left = conv_windows(x, k, tokens.valid, history, segments=tokens.segments,
                                     right_padded=tokens.right_padded)
        stacked = windows.astype(wide).reshape(batch, length, heads, features // heads, k)
        weights = (taps.astype(wide).reshape(heads, features // heads, k)[None, None]
                   + own.astype(wide).reshape(batch, length, heads, 1, k))
        return jnp.sum(stacked * weights, axis=-1).reshape(batch, length, features), left
