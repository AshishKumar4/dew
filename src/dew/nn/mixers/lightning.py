"""Lightning attention: MiniMax-Text-01's and MiniMax-M1's linear-attention layer.

A head's memory decays by one constant a token and takes each token's key and value, and a query
reads it (`MiniMaxText01LightningAttention`, modeling_minimax_text_01.py at MiniMaxAI/MiniMax-Text-01
a7351bf2, :210-339):

    S_t = exp(-r) S_t-1 + k_t v_t^T          o_t = q_t^T S_t

with `q`, `k` and `v` one projection under the model's activation, split per head in that order
(:261-264), and `r` the head's rate: ALiBi's slope for the head (`_build_slope_tensor`, :1234-1256)
times `1 - layer / (layers - 1) + 1e-5` (:1348), so the first layer forgets fastest, each factor in
fp32 as the reference multiplies its fp32 slopes by it; the layer is data the stack hands each
(`MixerCall.depth`), so the lightning layers are one kind and scan as one. The output is
RMS-normed over every head at once (`MiniMaxText01RMSNorm`, eps 1e-6), gated by a sigmoid of the
layer's input through `output_gate`, and projected back by `out_proj` (:328-334). The reference
computes it in blocks of 256 tokens (:281-313), the recurrence's chunked form, which is
`dew.nn.kernels.recurrence_chunk.chunk` without the delta rule; a decode token is the recurrence's
step (:316-326). A padded slot neither decays nor writes the memory: the reference zeroes its
values (:280-281), whose memory a left-padded row holds at zero anyway.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.nn.activations import logistic, silu
from dew.nn.attention_masks import slope_schedule
from dew.nn.dense import Dense
from dew.nn.flops import projection_flops, ssd_flops
from dew.nn.inputs import PLAIN_CALL, MixerCall, coordinates_of
from dew.nn.joined import projected_output, side_by_side
from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence import CHUNK_SIZE
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.kv_cache import Opened, admitted_rows, cache_variables, compute_dtype, is_staged, kept, stated
from dew.nn.linear import (
    Heads,
    fork_start,
    forked_scan,
    over_sequence,
    restarted,
    sequence_entered,
    sequence_split,
)
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.norms import RMSNorm, RmsRead
from dew.nn.precision import at_least_fp32, float32_dot_general
from dew.nn.residuals import Residual, recurrence_output

LIGHTNING = recurrence.Hooks(decay='scalar', delta=False)
"""The recurrence's form: one log decay a head, no delta rule, no write gate, no scale."""

ACTIVATIONS = {'silu': silu}
"""The activations the projection takes, by the config's `hidden_act`: every release's SiLU."""


def lightning_slopes(heads: int) -> tuple[float, ...]:
    """Each head's slope, ALiBi's (`get_slopes`, :1237-1251, `attention_masks.slope_schedule`), in double
    precision as the reference's Python computes them before it stores them in fp32: each group's base
    times itself to one power fewer (`start * start ** index`), which BLOOM's bias takes in float32."""
    return tuple(base * base ** (power - 1) for base, powers in slope_schedule(heads) for power in powers)


STATE = 'recurrent_state'
"""A lightning layer's decode cache leaf, each head's memory (`LightningAttention.cache_spec`)."""

class LightningAttention(nn.Module):
    """The token mixer of a MiniMax `linear_attention` layer. Parameter names are the release's:
    `qkv_proj` (each head's query, key and value side by side), `output_gate`, `norm/scale` over
    every head's channels, `out_proj`. `slopes` are its heads' (`lightning_slopes`), scaled by its
    place among `layers` (`MixerCall.depth`). The decode state is `recurrent_state` `[B, H, D, D]` in
    at least fp32, which the first decode call only allocates."""

    # A call over forks and a server's mixed call (`dew.nn.kv_cache.AdmittedRows`), each row its own state.
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})
    """Of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`), the documents that continue another
    (`dew.layout.Forks`), each from the memory its parent leaves (`dew.nn.linear.forked_scan`); none of the
    others: a recurrence reads every earlier token of its document, with no mask or bias to narrow it."""

    emb_features: int
    num_heads: int
    head_dim: int
    slopes: tuple[float, ...]
    layers: int
    activation: str = 'silu'
    chunk_size: int = CHUNK_SIZE
    norm_eps: float = 1e-6
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @property
    def features(self) -> int:
        return self.num_heads * self.head_dim

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The projections in and out, and the memory's write and read a token (`ssd_flops`'s count of
        the same two contractions)."""
        return (projection_flops(lengths, self.emb_features, 4 * self.features)
                + projection_flops(lengths, self.features, self.emb_features)
                + ssd_flops(lengths, self.num_heads, self.head_dim, self.head_dim))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """The projections, without the memory's contractions."""
        return self.model_flops(lengths) - ssd_flops(lengths, self.num_heads, self.head_dim, self.head_dim)

    def setup(self):
        if len(self.slopes) != self.num_heads:
            raise ValueError(f"a lightning layer holds one slope a head: {len(self.slopes)} slopes for "
                             f"{self.num_heads} heads")
        if self.layers < 2:
            raise ValueError(f"a lightning layer's rate falls from the first of its stack's layers to the "
                             f"last, so the stack holds two or more, not {self.layers}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"the projection's activation is one of {sorted(ACTIVATIONS)}, got "
                             f"{self.activation!r}")
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        self.qkv_proj = dense(3 * self.features, name='qkv_proj', kernel_axes=('embed', 'linear'))
        self.output_gate = dense(self.features, name='output_gate', kernel_axes=('embed', 'linear'))
        self.norm = RMSNorm(epsilon=self.norm_eps, scale_after_cast=True, dtype=self.dtype, name='norm')
        self.out_proj = dense(self.emb_features, name='out_proj', kernel_axes=('attention', 'embed'))

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The layer's decode cache for `rows` rows: each head's memory, in at least fp32, where the
        recurrence runs."""
        return {STATE: Opened((rows, self.num_heads, self.head_dim, self.head_dim),
                              at_least_fp32(compute_dtype(self, self.dtype)))}

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns its output projection's rows unchanged."""
        return type(self).__call__ is LightningAttention.__call__

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, *, _squares: RmsRead | None = None):
        batch, length, _ = x.shape
        tokens = coordinates_of(call.metadata, batch, length)
        shards = sequence_split(call.decode, tokens)
        # A server's mixed call runs its rows' memories apart, its projections and norm on its one row.
        admitted = admitted_rows(self, call.metadata, length, STATE) if call.decode else None
        # The gate rides the one projection of query, key and value (`joined.BesideCase.core`, row 21737).
        if (plan := side_by_side((self.qkv_proj, self.output_gate), x, core=1)) is not None:
            qkv_raw, gate_raw = plan()
        else:
            qkv_raw, gate_raw = self.qkv_proj(x), None
        qkv = ACTIVATIONS[self.activation](qkv_raw)
        heads = qkv.reshape(batch, length, self.num_heads, 3 * self.head_dim)
        query, key, value = jnp.split(heads, 3, axis=-1)
        wide = at_least_fp32(qkv.dtype)
        if call.depth is None:
            raise ValueError("a lightning layer's rates follow its place in the stack, which a decoder's "
                             "stack hands it (MixerCall.depth)")
        place = jnp.asarray(call.depth)[0, 0]
        # The release's fp32 slopes times its fp32 factor for the layer (:1348), in the state's dtype.
        factors = 1 - np.arange(self.layers) / (self.layers - 1) + 1e-5
        rates = jnp.asarray(self.slopes, wide) * jnp.asarray(factors, wide)[place]
        log_decay = jnp.broadcast_to(-rates, (batch, length, self.num_heads))
        if tokens.valid is not None:
            # exp(0) keeps the memory and a zero value writes nothing.
            log_decay = jnp.where(tokens.valid[:, :, None], log_decay, 0.0)
            value = jnp.where(tokens.valid[:, :, None, None], value, 0)
        held = None
        rows = batch if admitted is None else admitted.rows
        spec = self.cache_spec(rows) if call.decode else {}
        if call.decode:
            stated(spec, STATE, (rows, self.num_heads, self.head_dim, self.head_dim), wide)
            held = cache_variables(self, spec)[STATE]
        if tokens.forks is not None:
            # Each document from the memory its parent leaves, a root from the row's; a cached call's memory
            # left as it was.
            def forked_rule(heads, *, valid, starts, state, loads, stores, held):
                queries, keys, values, decay = heads
                return chunk(LIGHTNING, Chunk(queries, keys, jnp.where(valid[:, :, None, None], values, 0),
                                              log_decay=jnp.where(valid[:, :, None], decay, 0.0),
                                              state=state, starts=starts, loads=loads, stores=stores,
                                              held=held),
                             chunk_size=self.chunk_size, max_segments=tokens.max_segments)

            start = fork_start(None if held is None else held.value,
                               (batch, self.num_heads, self.head_dim, self.head_dim), wide)
            out = forked_scan((query, key, value, log_decay), forked_rule, tokens, start)
            out = self.norm(out.reshape(batch, length, self.features).astype(qkv.dtype))
            gate = self.output_gate(x) if gate_raw is None else gate_raw
            return projected_output(self.out_proj, logistic(gate) * out, None, _squares)
        if shards > 1:
            # Each shard runs its slice from the memory the earlier ones leave it (`_sequence_memory`); a
            # call split so is no decode call and holds no cache (`sequence_split`).
            # Its heads split too, each its own memory (`Heads`).
            out = over_sequence(functools.partial(_sequence_memory, chunk_size=self.chunk_size,
                                                  max_segments=tokens.max_segments),
                                shards, (query, key, value, log_decay, tokens.starts), (),
                                heads=Heads(self.num_heads, self.num_heads, dict.fromkeys(range(4), 2)))
        else:
            starts = None if admitted else tokens.starts

            def recur(heads, valid, state):
                # A decoding row's token stepped, a sequence's tokens chunked, from `state` where held, a
                # token that starts a document stepped from no memory (`restarted`).
                query, key, value, log_decay = heads
                if state is not None and is_staged() and admitted is None:
                    # A staged call's few tokens (`kv_cache.staged`, row 17289), each a decode token's step:
                    # its output, and the memory after each token, from that one pass.
                    def one(state, given):
                        query, key, value, log_decay, active, start = given
                        out, _, final = recurrence.step_reference(LIGHTNING, recurrence.Step(
                            state=restarted(state, start), query=query, key=key, value=value,
                            log_decay=log_decay, active=active))
                        return final, (out, final)

                    stepped = jax.tree.map(lambda leaf: jnp.moveaxis(leaf, 1, 0),
                                           (query, key, value, log_decay, valid, starts))
                    out, final = jax.lax.scan(one, state, stepped)[1]
                    return jnp.moveaxis(out, 0, 1), final
                if state is not None and query.shape[1] == 1:
                    out, _, final = recurrence.step_reference(LIGHTNING, recurrence.Step(
                        state=restarted(state, None if starts is None else starts[:, 0]), query=query[:, 0],
                        key=key[:, 0], value=value[:, 0], log_decay=log_decay[:, 0],
                        active=None if valid is None else valid[:, 0]))
                    return out[:, None], final
                # A full live row takes one slope per head, as FLA's g_gamma (each route broadcasts it
                # where it takes none, `recurrence_chunk._on_kernels`). Rows carrying a valid-token mask
                # retain their token-specific zero decays.
                constant = valid is None and admitted is None and generation.backend() == 'gpu'
                decay = -rates if constant else log_decay
                return chunk(LIGHTNING, Chunk(query, key, value, log_decay=decay, state=state,
                                              starts=starts,
                                              firsts=None if admitted else tokens.firsts),
                             chunk_size=self.chunk_size, max_segments=tokens.max_segments)

            heads = (query, key, value, log_decay)
            if admitted is not None and held is not None:
                out, final = admitted.held(recur, heads, tokens.valid, held.value, spec[STATE])
            else:
                out, final = recur(heads, tokens.valid, None if held is None else held.value)
            if held is not None:
                # The memory kept in the cache's dtype, as it always was.
                kept(held, final.astype(held.value.dtype), STATE)
        # The recurrence's output under both names a remat policy reads it by (`RESIDUALS`).
        out = recurrence_output(out)
        out = self.norm(out.reshape(batch, length, self.features).astype(qkv.dtype))
        gate = self.output_gate(x) if gate_raw is None else gate_raw
        return projected_output(self.out_proj, logistic(gate) * out, None, _squares)


def _sequence_memory(query, key, value, log_decay, starts, *, chunk_size: int, max_segments: int):
    """This shard's slice of the memory's recurrence, inside a `shard_map` that holds the sequence axis
    manual (`over_sequence`), from the memory the earlier shards leave it (`sequence_entered`), its span's
    decay a head's summed log decay."""
    def run(state):
        return chunk(LIGHTNING, Chunk(query, key, value, log_decay=log_decay, state=state, starts=starts),
                     chunk_size=chunk_size, max_segments=max_segments)

    return sequence_entered(run, jnp.sum(log_decay, axis=1), starts)


@dataclasses.dataclass(frozen=True)
class LightningAttentionMixer(MixerBase):
    """The `lightning_attention` kind: MiniMax's linear-attention layer in a stack of
    `num_hidden_layers` (None: its decoder's, `MixerContext.num_layers`), whose place in it sets its
    heads' rates (`LightningAttention`), by the reference's names; `hidden_act` the projection's activation
    and `block_size` the chunk the recurrence runs in, which changes no value but its rounding. The heads
    and their width are the context's: the layer's attention geometry, without its key/value heads, rotary
    or window."""

    residuals = (Residual.CONTEXT, Residual.SCAN)
    reads_depth = True
    # A server's mixed call: its rows' recurrences apart (`dew.nn.kv_cache.AdmittedRows`), its projections
    # on the call's one row.
    mixed_step = True
    # Each document from the memory its parent leaves (`dew.nn.linear.forked_scan`).
    reads_forks = True

    num_hidden_layers: int | None = None
    hidden_act: str = 'silu'
    block_size: int = CHUNK_SIZE

    def _layers(self, ctx: MixerContext) -> int:
        """The stack whose places set the layer's rates: `num_hidden_layers`, else its decoder's, which a
        stated one covers; a place past it would take the last place's rate."""
        layers = ctx.num_layers if self.num_hidden_layers is None else self.num_hidden_layers
        if layers is None:
            raise ValueError("a lightning layer's rates follow its place in a stack of num_hidden_layers "
                             "layers, which it states where no decoder's stack holds it")
        if ctx.num_layers is not None and layers < ctx.num_layers:
            raise ValueError(f"a lightning layer's rates follow its place in its decoder's {ctx.num_layers} "
                             f"layers, which num_hidden_layers={layers} holds too few of")
        return layers

    def build(self, ctx: MixerContext):
        if not ctx.causal:
            raise ValueError("lightning_attention requires causal=True; its recurrence has no "
                             "bidirectional mode")
        return functools.partial(
            LightningAttention,
            emb_features=ctx.emb_features,
            num_heads=ctx.num_heads,
            head_dim=ctx.head_dim,
            slopes=lightning_slopes(ctx.num_heads),
            layers=self._layers(ctx),
            activation=self.hidden_act,
            chunk_size=self.block_size,
            dtype=ctx.dtype,
            precision=ctx.precision)
